from pathlib import Path
import subprocess
f,=Path.cwd().glob('*7709066092906025232.pdf')
r=subprocess.run(['pdftotext','-f','4','-l','8','-enc','UTF-8',str(f),'-'],capture_output=True,check=True,timeout=15)
print(f)
print(r.stdout.decode("utf8"))
