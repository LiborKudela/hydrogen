# PID controller

Keeps a measured value at the value you want: it compares the two and sets its output
(a valve opening, a heater's power, a fan's speed…) to close the gap.

## At a glance

- **Wire it like this:** what you want → `reference`, what you measure → `feedback`,
  and `y` → whatever acts on the system.
- **Three actions:** *proportional* reacts to the error now, *integral* to the error that
  has built up over time, *derivative* to how fast the error changes. Any of them can be
  switched off by setting its gain to 0.
- **Limits:** with `limited` on, the output stays within `y_min` … `y_max`, the way a
  valve can't open more than fully. *Anti-windup* then keeps the integral from piling
  up while the output is stuck at a limit.
- **Start:** the output starts at `y_start`.

![The PID controller](images/pid_diagram.svg)

### Ports

| Port | Kind | What it carries |
|---|---|---|
| `reference` | input (×) | the value you want (the setpoint) |
| `feedback` | input (×) | the value measured |
| `y` | output (•) | the controller's output |

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `kp` | 1 | proportional gain: output per unit of error |
| `ki` | 0 1/s | integral gain; 0: no integral action |
| `kd` | 0 s | derivative gain; 0: no derivative action |
| `Tf` | 0.1 s | time over which the derivative is smoothed (> 0) |
| `y_start` | 0 | output at the start |
| `limited` | off | keep the output within `y_min` … `y_max` |
| `y_min`, `y_max` | 0, 1 | the output limits (with `limited` on) |
| `Ni` | 1 | strength of the anti-windup; 0 switches it off |
| `unit` | — | unit of the signals, for plots and checks |

The gains can be changed while a model runs.

## How it works

The error is what you want less what you measure:

$$
e = r - f
$$

The controller adds up its three actions into the command v:

$$
v = k_p\,e + x_i + k_d\,\dot{x}_d
$$

**Integral.** The state x_i gathers the error over time. It is kept in the units of
the output and starts at `y_start`. Without limits:

$$
\dot{x}_i = k_i\,e,\qquad x_i(0) = y_\mathrm{start}
$$

**Derivative.** A raw derivative of a measured signal is jumpy, and infinite at a step
of the reference. So the error is first smoothed by a lag of time T_f, and its rate of
change is taken from that:

$$
T_f\,\dot{x}_d = e - x_d
$$

As T_f goes to 0 this becomes the plain derivative de/dt. A value around a tenth of
k_d/k_p usually works.

**Output.** Without limits the output is the command, y = v. With `limited` on it is
clipped:

$$
y = \min(\max(v,\ y_\mathrm{min}),\ y_\mathrm{max})
$$

The corners are rounded over 0.1 % of the range, so the solver sees a smooth curve.

### Anti-windup

While the output is stuck at a limit, the error does not go away, and a plain integral
would keep growing ("winding up"). When the system finally comes back, all that
integral first has to unwind, and the measured value overshoots badly. The controller
prevents this by *back-calculation*: the part of the command the limit cut off, y − v,
is fed back into the integral:

$$
\dot{x}_i = k_i\left(e + N_i\,(y - v)\right)
$$

Inside the limits y = v and this is the plain integral. At a limit it pulls x_i back
towards where the output would just touch the limit, so there is little to unwind. Because the feedback scales with k_i, it disappears
by itself for a controller without integral action.

## What the gains do

![Step responses](images/pid_steps.svg)

Both charts show the PID's own equations driving a simple process: one that follows
its input with a lag of 60 s. The wanted value steps from 0 to 0.9 at 10 s.

- **Left.** With proportional action alone the value settles short of the target, at
  0.72. A P controller needs an error to give any output, so some error always
  remains. The integral removes that error; the derivative damps the overshoot it
  brings.
- **Right.** The output can't go above 1. Without anti-windup (red) the integral piles
  up during the climb, and the value overshoots and stays too high for minutes. With
  the default `Ni = 1` (green) it settles cleanly.

### Tuning, briefly

1. Start with `kp` alone and raise it until the response is quick but not ringing.
2. Add `ki` to remove the remaining error. Too much makes the value swing; a start is
   `ki ≈ kp / (the time the process takes to respond)`.
3. Add `kd` only if the response overshoots too much, and keep `Tf` small against the
   process's own time.

If the output must stay in a range (a valve 0…1, a heater 0…its rated power), turn on
`limited` and set `y_min`, `y_max`, and the anti-windup takes care of the rest.
