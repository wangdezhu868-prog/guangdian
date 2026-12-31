"""Exercise the sensor-packet interface, including late snapshots and new rounds."""
import argparse
import json
from pathlib import Path

import warp as wp

from win_lab.live_device import LivePolicy


@wp.kernel
def _check_slots(obs: wp.array4d(dtype=float), result: wp.array(dtype=int)):
    i = wp.tid()
    age = obs[0,0,i,4]
    if age < 0.0 or age > 0.32 or obs[0,1,i,4] >= 0.0:
        wp.atomic_or(result,0,1)
    if obs[0,0,i,2] != -1.0 or obs[0,0,i,3] != 0.0:
        wp.atomic_or(result,0,2)
    # The oldest track among 33 should have been excluded.
    if obs[0,0,i,0] == 950.0:
        wp.atomic_or(result,0,4)


def run(model=None):
    car = LivePolicy("red",model,policy_name="switch_raid_return")
    sample = Path(__file__).resolve().parents[1]/"vision_net"/"sample_plan_input.json"
    real_packet = json.loads(sample.read_text(encoding="utf8"))
    first = car.command(real_packet,own_xy=(200,1800),elapsed_s=0.)
    # External camera records form the test inputs. All track reduction is on GPU.
    wire = {"units":"mm","frame":"field","pieces":[
        dict(x=950.+i,y=1000.,team="white",value=10,team_confidence=.2,kind_confidence=.2,
             age_s=(33-i)*.01) for i in range(33)]}
    wire["pieces"].append(dict(x=1000.,y=1100.,team="red",value=5,age_s=2.5))
    car.command(wire,own_xy=(1000,1400),elapsed_s=.15)
    status=wp.zeros(1,dtype=int,device=car.device)
    wp.launch(_check_slots,32,[car.obs,status],device=car.device)
    if status.numpy().tolist()!=[0]:
        raise RuntimeError("Invalid stale/over-capacity/low-confidence track handling")
    stopped = car.command(wire,own_xy=(1000,1400),elapsed_s=120.)
    if stopped["vx_m_s"] or stopped["vy_m_s"] or stopped["action"]!="stop":
        raise RuntimeError("Missing stop at the end of regulation")
    car.reset(golden=True)
    goal = car.command(real_packet,own_xy=(200,1800),elapsed_s=0.)
    empty = dict(units="mm",frame="field",pieces=[])
    other = LivePolicy("white",model,policy_name="switch_raid_return")
    blind = other.command(empty,own_xy=(2800,200),elapsed_s=0.)
    return dict(device=car.device.name,policy=car.name,example=first,filtered_tracks_check=0,
                regulation_end=stopped,new_golden_round=goal,empty_white_view=blind)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=run(args.model)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=True))
