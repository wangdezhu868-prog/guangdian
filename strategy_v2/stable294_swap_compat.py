"""Pre-sampling amendment. The small dry run stopped at tick zero due to a name collision.
Preserve the inherited torch forward method and bind only the new predictor's batch interface.
No choices, seeds, comparison, or existing files change.
"""
import sys
from pathlib import Path
from strategy_v2.stable294_swap import prepare,read,save,digest
def main():
    sim=prepare()
    assert sim.design()==read(sim.PLAN)
    p=sim.PATH/"amendment.json"
    obj=dict(source=digest(Path(__file__)),previous=digest(sim.PLAN),
       reason="Fix name conflict on net before the first successful dry run. Preserve original forward operator. Keep all pair assignments.")
    if p.exists():assert obj==read(p)
    else:
        assert not any(sim.PATH.glob("*.npz"))
        save(p,obj)
    class Corrected(sim.Both):
        def ready(self):
            original=self.net
            super().ready()
            estimator=self.net
            assert callable(original) and not hasattr(original,"batch")
            self.net=original
            self.net.batch=estimator.batch
    sim.Both=Corrected
    assert sys.argv[1] in ("run","smoke")
    sim.run(sys.argv[1]=="smoke")
if __name__=="__main__":main()
