"""Independent fire-boundary functions. Time in seconds; temperatures in Celsius."""
import numpy as np

def iso834(t_s):
    t = np.asarray(t_s, dtype=float)
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError('invalid fire time')
    return 20 + 345*np.log10(1 + 8*t/60)

class TabulatedFire:
    def __init__(self, times, values):
        self.times = np.asarray(times, dtype=float).copy()
        self.values = np.asarray(values, dtype=float).copy()
        if self.times.ndim != 1 or len(self.times)<2 or self.values.shape != self.times.shape or not np.isfinite(self.times).all() or not np.isfinite(self.values).all() or not np.all(np.diff(self.times)>0) or np.min(self.values)<-273.15:
            raise ValueError('invalid tabulated fire')
    def __call__(self,t_s):
        if not np.isfinite(t_s) or not self.times[0]<=t_s<=self.times[-1]:
            raise ValueError('fire time outside table')
        return float(np.interp(t_s,self.times,self.values))
