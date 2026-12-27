"""Offline D/GMR 2023-04-21 target reference. No transport or vehicle access."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

import numpy as np


ARCHIVE = (Path(__file__).resolve().parents[2] / "1.Mini ROS小车附送资料" / "6.STM32运动底盘源码"
           / "适配STM32控制板_D版_2022.05.17-现在" / "Mini小车_D版STM32源码_2023.04.21(默认GMR编码器).zip")
STEP = np.float32(.01)
ZERO_FACTOR = np.float32(.9)
TICK_S = .01


def smooth(prev,cmd):
    """One float32 body-axis target update. Inputs in m/s (yaw in rad/s)."""
    v,u = np.float32(prev),np.float32(cmd)
    if not (math.isfinite(v) and math.isfinite(u)):
        raise ValueError("finite previous and requested targets required")
    v = v+STEP if u>0 else v-STEP if u<0 else v*ZERO_FACTOR
    # Preserve the firmware's comparisons even for a signed zero. In particular
    # the zero branch above does not cause a decaying sequence at the output.
    limit = u if u>=0 else -u
    return -limit if v < -limit else limit if v > limit else v


def decode_axis(q):
    """Signed wire value in mm/s or mrad/s to a single-precision request."""
    n = operator.index(q)
    if not -32768 <= n <= 32767:
        raise ValueError("int16 command required")
    return np.float32(n/1000.)


def replay(commands):
    """Each row is the latest complete request sampled at one controller tick."""
    state = np.zeros(3,dtype=np.float32)
    result = []
    for row in commands:
        if len(row)!=3:
            raise ValueError("expected three signed command values")
        for axis,value in enumerate(row):
            state[axis] = smooth(state[axis],decode_axis(value))
        result.append(state.copy())
    return np.asarray(result,dtype=np.float32).reshape(-1,3)


def cases():
    """Offline numeric vectors, including reversal, zero, asymmetry and saturation."""
    return ([ (0,0,0) ] + [(300,-180,120)]*37 + [(-300,180,-120)]*65
            + [(50,-5,0)]*12 + [(0,0,0)]*3 + [(-650,0,0)]*70
            + [(650,0,0)]*135 + [(0,0,-250)]*28 + [(0,0,250)]*55
            + [(0,0,0)] + [(i,1-i,0) for i in range(-302,304,7)])


# Verify the two complete unmodified source files before using their leaf
# functions. No vendor archive, source copy or executable ships with this file.
BALANCE = "BALANCE/balance.c"
SERIAL = "HARDWARE/usartx.c"
EXPECTED = {
    BALANCE: "62042de4b796e9a1926bd226bbd0467a4c4a51497d5d8d48b51fc1147d93bfce",
    SERIAL: "3db48945683467614bc20b1068687fad81cd536be33a145af4927ff846115f14",
}


def _read_archive(archive):
    data = {}
    with zipfile.ZipFile(archive) as z:
        for part,digest in EXPECTED.items():
            # Old Chinese zip names may not carry the UTF-8 flag.
            matches = [i for i in z.infolist() if i.filename.replace(chr(92),"/").endswith("/"+part)]
            if len(matches)!=1 or matches[0].file_size > 2**20:
                raise ValueError("missing, ambiguous or oversized member "+part)
            src = z.read(matches[0])
            if hashlib.sha256(src).hexdigest()!=digest:
                raise ValueError("unknown D/GMR source "+part)
            data[part] = src
    return data


def _leaf(src,name):
    # Only four simple, non-nested functions from the pinned release. Keep
    # original line numbers, drop comments with locale-dependent encodings.
    code = re.sub(rb"/\*.*?\*/|//[^\r\n]*",lambda m:b"\n"*m[0].count(b"\n"),src,flags=re.S)
    pattern = rb"(?m)^[ \t]*(?:void|float)\s+"+name.encode()+rb"\s*\([^;{}]*\)\s*\{[^{}]*\}"
    found = list(re.finditer(pattern,code))
    if len(found)!=1:
        raise ValueError("cannot isolate "+name)
    m = found[0]
    return m[0].decode("ascii"),1+code[:m.start()].count(b"\n")


_HEADER = """
#include <stdio.h>
#include <string.h>
#include <limits.h>
typedef unsigned char u8;
static struct { float VX, VY, VZ; } smooth_control;
"""
_HARNESS = r"""
static unsigned bits(float x) {
    unsigned u;
    memcpy(&u, &x, sizeof u);
    return u;
}
static float input_axis(int n) {
    unsigned short v = (unsigned short)n;
    return XYZ_Target_Speed_transition((u8)(v >> 8), (u8)v);
}
int main(void) {
    int a,b,c;
    if (CHAR_BIT!=8 || sizeof(float)!=4 || sizeof(unsigned)!=4 || sizeof(short)!=2) return 2;
    while (scanf("%d%d%d",&a,&b,&c)==3) {
        Smooth_control(input_axis(a),input_axis(b),input_axis(c));
        printf("%08x %08x %08x\n",bits(smooth_control.VX),bits(smooth_control.VY),bits(smooth_control.VZ));
    }
    return ferror(stdin) ? 3 : 0;
}
"""


def _native(source,compiler,rows):
    # Pipe the translation unit through stdin, never extract a firmware tree.
    # The executable exists only in this private scratch directory.
    with tempfile.TemporaryDirectory(prefix="gmr-leaves-") as folder:
        exe = Path(folder).resolve()/"compare.exe"
        flags = ["-std=c99","-O0","-fno-fast-math","-x","c","-","-o",str(exe)]
        subprocess.run([compiler,*flags],input=source.encode("ascii"),cwd=folder,
                       check=True,timeout=30)
        raw = "".join("%d %d %d\n"%row for row in rows)
        result = subprocess.run([str(exe)],input=raw.encode("ascii"),stdout=subprocess.PIPE,
                                cwd=folder,check=True,timeout=10)
    bits = np.array([int(v,16) for v in result.stdout.split()],dtype=np.uint32)
    if bits.size!=3*len(rows):
        raise ValueError("incomplete reference output")
    return bits.reshape(-1,3)


def verify(archive=ARCHIVE,compiler=None):
    data = _read_archive(archive)
    functions = [(BALANCE,"float_abs"),(BALANCE,"target_limit_float"),
                 (BALANCE,"Smooth_control"),(SERIAL,"XYZ_Target_Speed_transition")]
    lines,parts = {},[_HEADER]
    for part,name in functions:
        src,lines[name] = _leaf(data[part],name)
        parts.append(src)
    report = dict(member_sha256=dict(EXPECTED),source_lines=lines,
                  tick_s=TICK_S,step=float(STEP),native=None)
    if compiler:
        rows = cases()
        actual = replay(rows).view(np.uint32)
        expected = _native("\n".join([*parts,_HARNESS]),compiler,rows)
        diff = np.argwhere(actual!=expected)
        if len(diff):
            i,j = diff[0]
            raise ValueError(f"float bits differ at tick {i} axis {j}: "
                             f"Python {actual[i,j]:08x} C {expected[i,j]:08x}")
        report["native"] = dict(ticks=len(rows),axis_values=actual.size,bitwise_equal=True)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--cc",help="opt in to a local GCC-compatible compiler and temporary C comparison")
    args = p.parse_args()
    print(json.dumps(verify(args.archive,args.cc),indent=2))
