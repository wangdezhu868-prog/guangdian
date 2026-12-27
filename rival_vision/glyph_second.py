"""Train the same MobileNetV3-Small stages on the expanded mask bank."""
from . import glyph_train as fit
from pathlib import Path
import json
def main():
    fit.TARGET=fit.ROOT/"results"/"glyph2"
    fit.BANK=fit.ROOT/"cache"/"glyph_fonts.npz"
    fit.EPOCHS=58
    fit.main()
    spec=fit.TARGET/"fit.json"
    data=json.loads(spec.read_text("utf8"))
    data.update(second_run=fit.digest(Path(__file__)),bank_source=fit.digest(fit.ROOT/"glyph_fonts.py"),
                font_selection=json.loads((fit.ROOT/"cache"/"glyph_fonts.json").read_text("utf8")))
    spec.write_text(json.dumps(data,indent=2),"utf8")
if __name__=="__main__":main()
