"""Connect the read-only estimates to the independent bench clock. No serial port."""
def recorded_tick(loop,recorder,*,epoch_ns,clock_ns=None):
    """Call instead of loop.tick. One boot clock shared by all SensorLoop callbacks.

    Inputs are already expressed in field coordinates and in match seconds computed
    from epoch_ns. Capture the time of the decision and completion separately.
    Forecast of a continued read is observational. Log it up to, but not including,
    the first departure. There the selected action forecast takes precedence.
    """
    if type(epoch_ns) is not int or epoch_ns<0:raise ValueError("need integer epoch")
    if clock_ns is None:
        from hardware_v3.stop.log import ns
        clock_ns=ns
    anchor=clock_ns()
    if type(anchor) is not int or anchor<epoch_ns:raise ValueError("invalid anchor")
    t=(anchor-epoch_ns)/1e9
    result=loop.tick(t)
    if loop.golden or result.get("action")=="stop":return result
    planner=loop.policy
    predictions=None
    if 102.-1.e-7<=t<102.15-1.e-7 and planner.reports and planner.reports[0]["t"]==t:
        predictions=planner.forecast_mm()
    elif t<102.-1.e-7 and "if_read" in result:
        predictions=result["if_read"]["read_mm"]
    if predictions is not None:
        recorder.forecast(anchor_ns=anchor,ready_ns=clock_ns(),positions_mm=predictions)
    return result
