"""One-sheet transfer template from the verified upper-plate DXF hole schedule."""
from pathlib import Path
import csv
HERE=Path(__file__).resolve().parent

def plot():
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
       '<g font-family="Arial, sans-serif" fill="#163248" font-size="3.4">',
       '<text x="15" y="16" font-size="5.2">HQ 16    |    Upper plate   202 x 180 x 12 mm</text>',
       '<text x="15" y="23">Print at 100%. Check both 100 mm bars. +X points towards the target.</text>',
       '<text x="105" y="34" text-anchor="middle">FRONT   +X</text>',
       '<rect x="15" y="40" width="180" height="202" fill="none" stroke="black" stroke-width=".15"/>',
       '<path d="M15 196h180 M105 40v202" stroke="#9caabd" stroke-dasharray="2 1" stroke-width=".1"/>',
       '<text x="104" y="193" text-anchor="end">Pivot</text>']
    with (HERE/"cut"/"holes.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["board"]!="upper":continue
            x=195-float(row["y_from_right_mm"])
            y=242-float(row["x_from_rear_mm"])
            r=float(row["diameter_mm"])/2
            a.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="black" stroke-width=".17" fill="none"/>')
            a.append(f'<path d="M{x-5} {y}h10 M{x} {y-5}v10" stroke="black" stroke-width=".1"/>')
            a.append(f'<text x="{x}" y="{y+8}" text-anchor="middle">{r*2:g}</text>')
    a+=['<text x="195" y="249" text-anchor="end">Rear right datum (0,0)</text>',
        '<text x="15" y="260">Centre over the base. Transfer the four 9 mm holes only.</text>',
        '<path d="M15 273h100m-100 -2v4m100-4v4M27 98v100m-2-100h4m-4 100h4" stroke="#163248" stroke-width=".2" fill="none"/>',
        '<text x="65" y="281" text-anchor="middle">100 mm</text>',
        '<text x="31" y="147">100 mm</text>','</g></svg>']
    (HERE/"cut"/"upper_A4.svg").write_text("\n".join(a),"utf8")
if __name__=="__main__":plot()
