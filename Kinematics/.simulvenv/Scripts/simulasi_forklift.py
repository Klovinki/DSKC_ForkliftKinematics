import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation

# -- MATLAB Default Colors --
ML_BLUE = '#0072BD'
ML_RED = '#D95319'
ML_YELLOW = '#EDB120'
ML_PURPLE = '#7E2F8E'
ML_GREEN = '#77AC30'
ML_GRAY = '#F0F0F0'

# -- Plot Config --
plt.rcParams['keymap.save'] = []
plt.rcParams['keymap.quit'] = []
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 9

# ── Parameter ───────────────────────────────────────────────
L = 2.0       
TW = 1.2      
DT = 0.05     
V_MAX = 4.0
V_STEP = 0.2
PHI_MAX = np.radians(40)
PHI_STEP = np.radians(4)

# ── State ───────────────────────────────────────────────────
def make_state():
    return dict(x=0.0, y=0.0, theta=np.pi/2, v=0.0, phi=0.0, time=0.0)

state = make_state()
trail_x, trail_y = [0.0], [0.0]
running = [True]

def euler_update(s):
    s['x'] += s['v'] * np.cos(s['theta']) * DT
    s['y'] += s['v'] * np.sin(s['theta']) * DT
    s['theta'] += (s['v'] / L) * np.tan(s['phi']) * DT
    s['time'] += DT
    trail_x.append(s['x'])
    trail_y.append(s['y'])

# ── Draw Helpers ─────────────────────────────────────────────
def add_rect(ax, cx, cy, heading, hw, hl, fc, ec='black', lw=0.8, alpha=1.0, zorder=4):
    c, s = np.cos(heading), np.sin(heading)
    fwd, side = np.array([c, s]), np.array([-s, c])
    center = np.array([cx, cy])
    pts = np.array([
        center + hl*fwd + hw*side,
        center + hl*fwd - hw*side,
        center - hl*fwd - hw*side,
        center - hl*fwd + hw*side,
    ])
    p = plt.Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=zorder)
    ax.add_patch(p)
    return p

def draw_forklift(ax, x, y, theta, phi):
    patches = []
    c, s = np.cos(theta), np.sin(theta)
    fwd, side = np.array([c, s]), np.array([-s, c])

    # 1. Bodi Utama (MATLAB Yellow)
    patches.append(add_rect(ax, x, y, theta, TW/2+0.1, L/2+0.1, ML_YELLOW))
    
    # 2. Counterweight
    pos_back = np.array([x, y]) - (L/2 * fwd)
    patches.append(add_rect(ax, pos_back[0], pos_back[1], theta, TW/2, 0.3, '#555555'))

    # 3. Garpu (Forks)
    fork_l = 0.8
    for side_m in [1, -1]:
        fx = x + (L/2 + 0.2 + fork_l/2)*fwd[0] + (side_m * 0.35)*side[0]
        fy = y + (L/2 + 0.2 + fork_l/2)*fwd[1] + (side_m * 0.35)*side[1]
        patches.append(add_rect(ax, fx, fy, theta, 0.05, fork_l/2, '#AAAAAA', zorder=3))

    # 4. Roda
    wh_l, wh_w = 0.28, 0.12
    wheel_defs = [(L/2, TW/2, phi), (L/2, -TW/2, phi), (-L/2, TW/2, 0), (-L/2, -TW/2, 0)]
    for (lf, ls, steer) in wheel_defs:
        wx = x + lf*fwd[0] + ls*side[0]
        wy = y + lf*fwd[1] + ls*side[1]
        patches.append(add_rect(ax, wx, wy, theta+steer, wh_w, wh_l, 'black', zorder=5))

    return patches

# ── Dashboard Layout (MATLAB Style) ──────────────────────────
fig = plt.figure(figsize=(12, 7), facecolor=ML_GRAY)
gs = gridspec.GridSpec(3, 4, figure=fig, left=0.08, right=0.95, top=0.92, bottom=0.08, hspace=0.5, wspace=0.4)

# Main Arena
ax = fig.add_subplot(gs[:, :3])
ax.set_facecolor('white')
ax.set_aspect('equal')
ax.grid(True, color='#DDDDDD', lw=0.5, linestyle='--')
ax.set_title('Vehicle Simulation Environment', fontsize=10, weight='bold')

# Telemetry Panels (Simulink Scope Style)
def setup_panel(pos, title, ylim, color):
    a = fig.add_subplot(pos)
    a.set_facecolor('white')
    a.set_title(title, fontsize=8, loc='center')
    a.set_ylim(ylim); a.set_xlim(0, 100)
    a.grid(True, color='#EEEEEE')
    a.tick_params(axis='both', labelsize=7)
    ln, = a.plot([], [], color=color, lw=1.2)
    return a, ln

ax_v, ln_v = setup_panel(gs[0, 3], "Velocity (m/s)", (-V_MAX-1, V_MAX+1), ML_BLUE)
ax_p, ln_p = setup_panel(gs[1, 3], "Steer Angle (deg)", (-50, 50), ML_RED)
ax_t, ln_t = setup_panel(gs[2, 3], "Heading (deg)", (0, 360), ML_GREEN)

# UI Elements
fig.text(0.5, 0.96, 'MATLAB-Style Forklift Simulation Control', ha='center', size=12, weight='bold')
instructions = 'Manual Control: [W,A,S,D] | Reset: [R] | Exit: [ESC]'
fig.text(0.08, 0.02, instructions, size=8, color='#333333', style='italic')

# HUD text with MATLAB annotation style
state_txt = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top', 
                    family='monospace', fontsize=8, 
                    bbox=dict(facecolor='white', edgecolor='#CCCCCC', alpha=0.8))

trail_ln, = ax.plot([], [], color=ML_BLUE, lw=0.8, linestyle=':', alpha=0.5, zorder=1)
fk_patches = []

hist_v, hist_p, hist_t = [0.0]*100, [0.0]*100, [0.0]*100

# ── Interaction ──────────────────────────────────────────────
def on_key(event):
    if event.key in ('w', 'up'):    state['v'] = min(state['v']+V_STEP, V_MAX)
    elif event.key in ('s', 'down'):  state['v'] = max(state['v']-V_STEP, -V_MAX)
    elif event.key in ('a', 'left'):  state['phi'] = min(state['phi']+PHI_STEP, PHI_MAX)
    elif event.key in ('d', 'right'): state['phi'] = max(state['phi']-PHI_STEP, -PHI_MAX)
    elif event.key == ' ':            state['v'] = 0.0
    elif event.key == 'r':
        state.update(make_state()); trail_x[:] = [0.0]; trail_y[:] = [0.0]
    elif event.key in ('q', 'escape'):
        running[0] = False; plt.close(fig)

fig.canvas.mpl_connect('key_press_event', on_key)

# ── Animation ────────────────────────────────────────────────
def animate(_):
    if not running[0]: return
    euler_update(state)
    
    x, y, th, v, phi = state['x'], state['y'], state['theta'], state['v'], state['phi']
    
    # Update History
    hist_v.append(v); hist_v.pop(0)
    hist_p.append(np.degrees(phi)); hist_p.pop(0)
    hist_t.append(np.degrees(th) % 360); hist_t.pop(0)

    # Update Visuals
    trail_ln.set_data(trail_x, trail_y)
    ax.set_xlim(x-8, x+8); ax.set_ylim(y-8, y+8)

    global fk_patches
    for p in fk_patches: p.remove()
    fk_patches = draw_forklift(ax, x, y, th, phi)

    # HUD Text
    state_txt.set_text(f"  X: {x:+.2f} m\n  Y: {y:+.2f} m\n  θ: {np.degrees(th):.1f}°\n  V: {v:+.2f} m/s")

    # Plot Telemetry
    ln_v.set_data(range(100), hist_v)
    ln_p.set_data(range(100), hist_p)
    ln_t.set_data(range(100), hist_t)

ani = animation.FuncAnimation(fig, animate, interval=int(DT*1000), blit=False, cache_frame_data=False)
plt.show()