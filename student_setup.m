% Function to setup and perform any one-time computations
function [ctrl, student_data] = student_setup(x0, consts)
    
    % --- IDENTIFICATION ---
    student_data.id = 3037308491;
    student_data.nick_name = 'Solok';
    
    % ---------------------------------------------------------------
    % VERTICAL GUIDANCE
    % Controls how the rocket descends and handles vertical acceleration.
    % ---------------------------------------------------------------
    ctrl.gain_z_sink      = 0.18;             % Proportional gain: How fast target descent speed increases with altitude.
    ctrl.target_vz_ground = 0.8;              % The target touchdown speed (m/s) right at z = 0.
    ctrl.max_fall_spd     = 38.0;             % Absolute maximum freefall speed allowed (m/s).
    ctrl.max_fall_spd_rec = 16.0;             % Slower max fall speed allowed when the rocket is tumbling/recovering.
    ctrl.gain_vz          = 6.0;              % Proportional gain (P): Converts vertical velocity error into acceleration command.
    ctrl.min_accel_z      = -0.80 * consts.g; % Minimum vertical acceleration (allows falling, but not faster than 0.8g).
    ctrl.max_accel_z      =  1.45 * consts.g; % Maximum braking acceleration (1.5g upward).
 
    % ---------------------------------------------------------------
    % HORIZONTAL VELOCITY GUIDANCE (Gain Scheduled)
    % Controls horizontal drift. The parameters are scheduled into three 
    % altitude tiers (high, mid, low) so the rocket flies aggressively 
    % up high, but becomes very gentle and precise near the ground.
    % ---------------------------------------------------------------
    % Position to Velocity (P-gains): Converts horizontal error (m) into target horizontal speed (m/s)
    ctrl.gain_y_spd_hi = 0.12; % Aggressive tracking up high
    ctrl.gain_y_spd_mid  = 0.130; % Very aggressive tracking in mid-air to lock in the landing pad
    ctrl.gain_y_spd_lo  = 0.04; % Gentle tracking near ground to prevent swaying
    
    % Velocity to Acceleration (P-gains): Converts velocity error into an acceleration command
    ctrl.gain_vy_acc_hi = 0.80;
    ctrl.gain_vy_acc_mid  = 0.90;
    ctrl.gain_vy_acc_lo  = 0.90;
    
    % Velocity Caps: Maximum allowed horizontal travel speed
    ctrl.cap_vy_hi = 20.0;
    ctrl.cap_vy_mid  =  9.0;
    ctrl.cap_vy_lo  =  3.5;  % Severely restricted near the ground for a soft landing
    
    % Acceleration Caps: Maximum allowed horizontal pull
    ctrl.cap_ay_hi = 4.5;
    ctrl.cap_ay_mid  = 5.0;
    ctrl.cap_ay_lo  = 0.8;   % Low accel near ground prevents sudden jerks
    
    % Tilt Limits: Maximum allowed body angle used to achieve horizontal acceleration
    ctrl.cap_tilt_hi = 20*pi/180; % Allowed to lean 20 deg at high altitudes
    ctrl.cap_tilt_mid  = 22*pi/180;
    ctrl.cap_tilt_lo  =  5*pi/180; % Forced to stay almost perfectly upright (5 deg max) at touchdown
 
    % ---------------------------------------------------------------
    % ATTITUDE RECOVERY MODE
    % Triggers when the rocket tilts dangerously far or spins too fast.
    % ---------------------------------------------------------------
    ctrl.thresh_tilt_rec     = 35*pi/180;   % Tilt threshold to abandon normal guidance and trigger recovery.
    ctrl.thresh_spin_rec     = 2.5;         % Spin rate threshold (rad/s) to trigger recovery.
    ctrl.gain_p_tilt_rec     = 1.20;        % Proportional gain to force the rocket upright.
    ctrl.gain_d_tilt_rec     = 1.40;        % Derivative gain (damping) to stop the rocket from swinging past upright.
    ctrl.margin_brake_rec    = 0.80;        % Time-optimal switching margin used in nonlinear recovery logic.
    ctrl.thresh_tilt_inv     = 90*pi/180;   % Angle beyond which the rocket is considered "upside down".
    ctrl.cap_gimbal_rec      = 50*pi/180;   % Wider gimbal limit allowed *only* during recovery for massive torque.
 
    % ---------------------------------------------------------------
    % NORMAL ATTITUDE SLIDING MODE / PD CONTROL
    % Controls the main body angle (theta) of the rocket during normal flight.
    % Uses a Sliding Mode Controller (SMC) for robust tracking.
    % ---------------------------------------------------------------
    ctrl.gain_p_tilt      = 1.30;        % Proportional gain for standard attitude tracking.
    ctrl.gain_d_tilt      = 2.00;        % Derivative gain (heavy damping to prevent pendular swinging).
    ctrl.smc_lambda_tilt  = 0.750;       % SMC bandwidth (how fast the state converges to the sliding surface).
    ctrl.smc_eta_tilt     = 0.07;        % SMC robust switching gain (the "kick" applied when off-target).
    ctrl.smc_phi_tilt     = 0.20;        % SMC boundary layer thickness (smooths out the kick to prevent chattering).
    ctrl.cap_gimbal_norm  = 18*pi/180;   % Normal strict limit for how far the gimbal can swing (18 deg).
 
    % ---------------------------------------------------------------
    % GIMBAL ANGLE TRACKING
    % Controls the engine nozzle (psi) to achieve the body rotations commanded above.
    % ---------------------------------------------------------------
    ctrl.gain_p_gimbal      = 8.0;     % High P-gain to snap the gimbal into place quickly.
    ctrl.gain_d_gimbal      = 4.0;     % D-gain to prevent the gimbal from overshooting its target angle.
    ctrl.gain_p_gimbal_rec  = 7.0;     % Slightly softer P-gain during recovery to avoid over-torquing.
    ctrl.gain_d_gimbal_rec  = 4.0;     % Standard D-gain for recovery.
 
    % ---------------------------------------------------------------
    % THRUST MANAGEMENT
    % Scales and limits the main engine thrust.
    % ---------------------------------------------------------------
    ctrl.min_cos_val          = 0.18; % Protects against div-by-zero when the rocket is horizontal.
    ctrl.floor_thrust_norm    = 0.50; % Minimum thrust allowed in normal flight (50% of hover thrust).
    ctrl.floor_thrust_rec     = 0.30; % Minimum thrust allowed during standard recovery.
    ctrl.spike_thrust_bad_ang = 1.30; % Massive thrust spike (130% hover) applied to blast air through the gimbal to force a turn.
    ctrl.cap_ang_accel        = 10.0; % Hard cap on commanded angular acceleration (rad/s^2) to prevent math blow-ups.
 
    % ---------------------------------------------------------------
    % INVERTED (UPSIDE-DOWN) RECOVERY
    % Special state machine purely for fixing a rocket starting at extreme angles.
    % ---------------------------------------------------------------
    ctrl.cmd_gimbal_inv         = 35*pi/180; % Gimbal angle commanded to aggressively flip the rocket.
    ctrl.tol_gimbal_inv         = 8*pi/180; % Tolerance: Gimbal must be within 8 deg of target before firing main thrust.
    ctrl.tol_spin_gimbal_inv    = 0.40;      % Tolerance: Gimbal must be relatively still before firing main thrust.
    ctrl.gain_p_gimbal_inv      = 5.0;       % P-gain for gimbal when upside down.
    ctrl.gain_d_gimbal_inv      = 5.0;       % High D-gain to stabilize gimbal when upside down.
    ctrl.cap_torque_inv         = 10.0;      % Higher max torque allowed to swing the heavy upside-down rocket.
    
    % Thrust scaling factors based on what the inverted recovery is currently doing:
    ctrl.scale_thrust_inv_pos   = 0.22;      % Very low thrust used just to swivel the gimbal into position without pushing the rocket down.
    ctrl.scale_thrust_inv_rdy   = 0.55;      % Medium thrust applied once gimbal is locked in to start the flip.
    ctrl.scale_thrust_inv_fall  = 0.70;      % Higher thrust applied if the rocket is plummeting too fast while upside down.
 
    % ---------------------------------------------------------------
    % ODE / INTEGRATOR CONFIG
    % ---------------------------------------------------------------
    ctrl.ode_type      = 0; % Uses ode45
    ctrl.N_integrators = 0; % No extra integrator states appended to the state vector.
end