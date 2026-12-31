"""RoboCup STP-style play applicability, applied to observed Xiangqi lanes.

The rules below are competition-specific hypotheses evaluated in the league.
Architecture: Browning et al., Skills, Tactics, and Plays for Multi-Robot Control
(https://www.cs.cmu.edu/~mmv/papers/05STP-IEEE.pdf). The score/time-conditioned
choice follows McMillen and Veloso (https://www.cs.cmu.edu/~mmv/papers/08dars-colin.pdf).
"""
import warp as wp


MIX_NAMES = ("switch_raid_return", "switch_lead_lock", "switch_split_score", "switch_gate_race")


@wp.func
def choose_expert(style: int, now: float, margin: float, count: float,
                  uncertain: float, center_count: float, own_goal: float,
                  enemy_goal: float, away_mm: float, away_age: float,
                  enemy_seen: bool, golden: int):
    expert = int(0)
    if golden != 0:
        return expert
    if style == 20:
        # Alternate between operating on an observed bank of opposing points
        # and collecting at home. Inspect a stale gate when there is time to return.
        if enemy_goal >= 1.0:
            expert = 1
        elif count < 2.0 or (away_age > 18.0 and now < 91.0 and away_mm < 1700.0):
            expert = 7
        elif enemy_seen and center_count >= 5.0:
            expert = 2
    elif style == 21:
        if margin >= 1.0 and now >= 63.0:
            if enemy_seen and own_goal > 0.0:
                expert = 6
            else:
                expert = 11  # deny a recoverable stripe; retains own scoring fallback
        elif margin < -0.5 and enemy_goal >= 1.0:
            expert = 1
        elif margin < -0.5:
            expert = 17
        elif center_count >= 6.0 and enemy_seen:
            expert = 2
    elif style == 22:
        # A cluttered first encounter favours splitting, while an open lane
        # after that first contact favours staging followed by a goal push.
        if enemy_goal >= 3.0 and (margin < 0.0 or now >= 85.0):
            expert = 1
        elif center_count >= 7.0 and now <= 24.0:
            expert = 14
        elif now < 72.0 and count >= 3.0 and (center_count >= 3.0 or uncertain > 0.4):
            expert = 5
        elif now >= 101.0 and margin >= 2.0 and enemy_seen:
            expert = 6
    elif style == 23:
        # Switch between the two gates, with a midfield intercept only when
        # an opponent and a contested central bundle have both been observed.
        if now >= 94.0 and margin > 0.5 and own_goal > 0.0 and enemy_seen:
            expert = 6
        elif enemy_goal >= 1.0 and (enemy_goal >= own_goal or away_mm < 850.0):
            expert = 1
        elif enemy_seen and center_count >= 3.0 and now < 96.0:
            expert = 2
        elif count < 3.0 and away_age > 10.0 and now < 100.0:
            expert = 7
        elif uncertain > 0.55 and now < 65.0:
            expert = 16
        else:
            expert = 17
    return expert
