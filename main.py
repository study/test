#!/usr/bin/env python3

import argparse
import hashlib
import math
import os
import struct
import sys
import zlib

import cv2
import numpy as np
from reedsolo import RSCodec

SCR_W, SCR_H = 3840, 2160
MODULE = 4
BPM = 3
ECC = 64
OUT = "frames"

MARGIN = 48
MAGIC = 0xC5
FILE_MAGIC = b"SCF1"
BORDER, GAP = 32, 8
HDR_X0, HDR_W, HDR_Y0, HDR_H = 0.02, 0.96, 0.02, 0.03
HDR_ROWS, HDR_COLS = 2, 96
HDR_FMT = ">BHHBBBBHB"
HDR_PARITY = 12
MARK_STEP = 48
MARK = np.array([[1, 1, 1, 1, 1, 1, 1],
                 [1, 0, 0, 0, 0, 0, 1],
                 [1, 0, 1, 1, 1, 0, 1],
                 [1, 0, 1, 0, 1, 0, 1],
                 [1, 0, 1, 1, 1, 0, 1],
                 [1, 0, 0, 0, 0, 0, 1],
                 [1, 1, 1, 1, 1, 1, 1]], np.uint8)


class Layout:
    """Everything that follows from (quad size, module size, bits per module)."""

    def __init__(self, wq, hq, m, bpm, nsym):
        self.wq, self.hq, self.m, self.bpm, self.nsym = wq, hq, m, bpm, nsym
        self.gx0 = BORDER + GAP
        self.gy0 = math.ceil((HDR_Y0 + HDR_H) * hq) + GAP
        self.gw = (wq - 2 * (BORDER + GAP)) // m
        self.gh = (hq - self.gy0 - BORDER - GAP) // m
        if self.gw < 20 or self.gh < 20:
            raise ValueError("screen too small")
        self.mx = np.round(np.linspace(3, self.gw - 4, max(2, round(self.gw / MARK_STEP) + 1))).astype(int)
        self.my = np.round(np.linspace(3, self.gh - 4, max(2, round(self.gh / MARK_STEP) + 1))).astype(int)
        mask = np.zeros((self.gh, self.gw), bool)
        for y in self.my:
            for x in self.mx:
                mask[y - 3:y + 4, x - 3:x + 4] = True
        self.mark_mask = mask
        self.data_idx = np.flatnonzero(~mask)
        self.nbits = len(self.data_idx) * bpm
        self.nblocks = (self.nbits // 8) // 255
        self.k = 255 - nsym
        self.payload = self.nblocks * self.k - 8      # bytes of file data per frame


def whiten(n, idx):
    return np.random.RandomState(1000 + idx).randint(0, 256, n, dtype=np.uint8)


def render_frame(lay, idx, total, file_id, chunk):
    rs = RSCodec(lay.nsym)
    body = struct.pack(">II", len(chunk), zlib.crc32(chunk)) + chunk
    body += bytes(lay.nblocks * lay.k - len(body))
    code = np.frombuffer(bytes(rs.encode(body)), np.uint8).reshape(lay.nblocks, 255)
    stream = np.zeros(math.ceil(lay.nbits / 8), np.uint8)
    stream[:code.size] = code.T.ravel()                 # interleave across blocks
    stream ^= whiten(len(stream), idx)
    bits = np.unpackbits(stream)[:lay.nbits].reshape(-1, lay.bpm)

    grid = np.zeros((lay.gh * lay.gw, 3), np.uint8)
    grid[lay.data_idx] = bits * 255
    grid = grid.reshape(lay.gh, lay.gw, 3)
    for y in lay.my:
        for x in lay.mx:
            grid[y - 3:y + 4, x - 3:x + 4] = MARK[:, :, None] * 255

    img = np.full((SCR_H, SCR_W, 3), 255, np.uint8)
    q = img[MARGIN:-MARGIN, MARGIN:-MARGIN]       # the border quad
    q[:] = 0
    q[BORDER:-BORDER, BORDER:-BORDER] = 255
    hdr = struct.pack(HDR_FMT, MAGIC, lay.wq, lay.hq, lay.m, lay.bpm, idx, total, file_id, lay.nsym)
    hbits = np.unpackbits(np.frombuffer(bytes(RSCodec(HDR_PARITY).encode(hdr)), np.uint8))
    hbits = hbits.reshape(HDR_ROWS, HDR_COLS)
    xe = np.round((HDR_X0 + HDR_W * np.arange(HDR_COLS + 1) / HDR_COLS) * lay.wq).astype(int)
    ye = np.round((HDR_Y0 + HDR_H * np.arange(HDR_ROWS + 1) / HDR_ROWS) * lay.hq).astype(int)
    for r in range(HDR_ROWS):
        for c in range(HDR_COLS):
            q[ye[r]:ye[r + 1], xe[c]:xe[c + 1]] = 255 * hbits[r, c]
    big = grid.repeat(lay.m, 0).repeat(lay.m, 1)
    q[lay.gy0:lay.gy0 + big.shape[0], lay.gx0:lay.gx0 + big.shape[1]] = big
    return img


def encode(path_in):
    lay = Layout(SCR_W - 2 * MARGIN, SCR_H - 2 * MARGIN, MODULE, BPM, ECC)
    raw = open(path_in, "rb").read()
    comp = zlib.compress(raw, 9)
    flag, body = (1, comp) if len(comp) < len(raw) else (0, raw)
    blob = FILE_MAGIC + struct.pack(">BI", flag, len(raw)) + hashlib.sha256(raw).digest()[:16] + body
    total = max(1, math.ceil(len(blob) / lay.payload))
    if total > 16:
        sys.exit("needs a lot of frs")
    file_id = zlib.crc32(blob) & 0xFFFF
    os.makedirs(OUT, exist_ok=True)
    for i in range(total):
        chunk = blob[i * lay.payload:(i + 1) * lay.payload]
        img = render_frame(lay, i, total, file_id, chunk)
        path = os.path.join(OUT, f"{i + 1:03d}_{total:03d}.png")
        cv2.imwrite(path, img[:, :, ::-1])
        print("wrote", path)
    print(f"{len(raw)} bytes -> {total} frame(s); grid {lay.gw}x{lay.gh} modules of {MODULE}px, "
          f"{2 ** BPM} colours, {lay.payload} payload bytes/frame, "
          f"RS(255,{lay.k}) corrects {ECC // 2} bad bytes per block")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    encode(ap.parse_args().input)


if __name__ == "__main__":
    main()
