function [u, integrator_dx] = student_controller(t, x_full, consts, ctrl)
    
    % ===============================================================
    % STATE EXTRACTION
    % Unpack the state vector into usable physical variables.
    % ===============================================================
    state_vector = x_full(1:9);
    y        = state_vector(1); z        = state_vector(2); 
    tilt     = state_vector(3); gmb      = state_vector(4);
    vel_y    = state_vector(5); vel_z    = state_vector(6); 
    spin_tilt= state_vector(7); spin_gmb = state_vector(8);
    mass     = state_vector(9);
    
    % Calculate the current moment of inertia based on remaining fuel mass
    inertia  = consts.Jm * mass;
 
    % Keep angles within the -pi to pi range to prevent math errors
    tilt_wrap = wrap_angle(tilt);
    gmb_wrap  = wrap_angle(gmb);
    
    % Calculate true altitude of the rocket's lowest point (accounting for length L)
    alt_true  = max(z - consts.L, 0);
    
    % Return empty array for integrators since we are using a pure state-based controller
    integrator_dx = zeros(0,1);
 
    % ===============================================================
    % RECOVERY STATE MACHINE FLAGS
    % Determine if the rocket is in a dangerous orientation.
    % ===============================================================
    is_upside_down = abs(tilt_wrap) >= ctrl.thresh_tilt_inv;
    is_recovering  = is_upside_down ...
                  || abs(tilt_wrap) > ctrl.thresh_tilt_rec ...
                  || abs(spin_tilt) > ctrl.thresh_spin_rec;
 
    % ===============================================================
    % 1. VERTICAL GUIDANCE
    % Determine how fast we want to fall, and how much vertical acceleration we need.
    % ===============================================================
    % Desired fall speed increases linearly with altitude
    target_vel_z = -(ctrl.target_vz_ground + ctrl.gain_z_sink * alt_true);
    target_vel_z = max(target_vel_z, -ctrl.max_fall_spd); % Cap the max fall speed
    
    % If tumbling, force a slower, safer fall speed limit
    if is_recovering
        target_vel_z = max(target_vel_z, -ctrl.max_fall_spd_rec);
    end
    
    % Proportional control (P-gain) to find required vertical acceleration
    cmd_accel_z = ctrl.gain_vz * (target_vel_z - vel_z);
    cmd_accel_z = bound_val(cmd_accel_z, ctrl.min_accel_z, ctrl.max_accel_z); 
 
    % ===============================================================
    % 2. HORIZONTAL GUIDANCE (GAIN SCHEDULING)
    % Calculate horizontal acceleration needs based on altitude.
    % ===============================================================
    % Calculate blending fractions (0 to 1) depending on current altitude
    blend_hi  = bound_val((z - 3*consts.L) / (5*consts.L), 0, 1);
    blend_lo  = bound_val(1 - (z - consts.L) / (2*consts.L), 0, 1);
    blend_mid = max(1 - blend_hi - blend_lo, 0);
 
    % Blend the gains: Aggressive up high, gentle near the ground
    active_gain_y     = ctrl.gain_y_spd_lo*blend_lo   + ctrl.gain_y_spd_mid*blend_mid   + ctrl.gain_y_spd_hi*blend_hi;
    active_gain_vy    = ctrl.gain_vy_acc_lo*blend_lo  + ctrl.gain_vy_acc_mid*blend_mid  + ctrl.gain_vy_acc_hi*blend_hi;
    active_cap_vy     = ctrl.cap_vy_lo*blend_lo       + ctrl.cap_vy_mid*blend_mid       + ctrl.cap_vy_hi*blend_hi;
    active_cap_ay     = ctrl.cap_ay_lo*blend_lo       + ctrl.cap_ay_mid*blend_mid       + ctrl.cap_ay_hi*blend_hi;
    active_cap_tilt   = ctrl.cap_tilt_lo*blend_lo     + ctrl.cap_tilt_mid*blend_mid     + ctrl.cap_tilt_hi*blend_hi;
 
    if is_recovering
        % If recovering, ignore horizontal drift entirely. Focus on surviving.
        cmd_accel_y     = 0;
        target_tilt     = 0;
        active_cap_tilt = ctrl.cap_tilt_lo;
    else
        % Normal horizontal PD control
        target_vel_y = bound_val(-active_gain_y * y, -active_cap_vy, active_cap_vy); 
        cmd_accel_y  = active_gain_vy * (target_vel_y - vel_y);                 
        
        % Deadband: Stop over-correcting if we are practically perfectly centered
        if abs(y) < 1.0 && abs(vel_y) < 0.35
            cmd_accel_y = 0;
        end
        cmd_accel_y = bound_val(cmd_accel_y, -active_cap_ay, active_cap_ay);
        
        % Flat-map inversion: Convert horizontal/vertical acceleration into a desired tilt angle
        target_alpha = atan2(-cmd_accel_y, consts.g + cmd_accel_z);
        target_tilt  = bound_val(target_alpha, -active_cap_tilt, active_cap_tilt);
        
        % Force the rocket to gradually stand perfectly upright in the last 1.5 to 3 lengths of altitude
        blend_upright = bound_val((z - 1.5*consts.L) / (3*consts.L), 0, 1);
        target_tilt   = blend_upright * target_tilt;
    end
 
    % ===============================================================
    % 3. THRUST COMMAND
    % Calculate the actual fuel/thrust required from the main engine.
    % ===============================================================
    actual_alpha  = tilt_wrap + gmb_wrap; 
    cos_alpha_raw = cos(actual_alpha);
    cos_alpha_safe= max(cos_alpha_raw, ctrl.min_cos_val); 
    thrust_hover  = mass * consts.g / consts.gamma;    
 
    if is_recovering && cos_alpha_raw < ctrl.min_cos_val
        % If sideways, blast the engine to push air through the gimbal and force a turn
        thrust_cmd = ctrl.spike_thrust_bad_ang * thrust_hover;
    else
        % Normal thrust calculation: push enough to satisfy the vertical acceleration command
        thrust_cmd = mass * (consts.g + cmd_accel_z) / (consts.gamma * cos_alpha_safe);
    end
    
    % If moving upwards and mostly upright, dial back thrust so we don't accidentally fly back into space
    if vel_z > 0 && cos_alpha_raw > ctrl.min_cos_val
        thrust_cmd = min(thrust_cmd, 0.90 * mass * consts.g / (consts.gamma * cos_alpha_safe));
    end
    
    % Apply hard minimums so the engine never shuts off completely when needed
    if is_recovering
        thrust_cmd = max(thrust_cmd, ctrl.floor_thrust_rec * thrust_hover);
    else
        thrust_cmd = max(thrust_cmd, ctrl.floor_thrust_norm * thrust_hover);
    end
    
    thrust_cmd = bound_val(thrust_cmd, consts.min.fT, consts.max.fT); 
 
    % ===============================================================
    % 4. UPSIDE-DOWN RECOVERY
    % Special sequence to flip the rocket before firing main thrust.
    % ===============================================================
    if is_upside_down
        target_gmb = sign(tilt_wrap) * ctrl.cmd_gimbal_inv; 
        err_gmb    = wrap_angle(gmb_wrap - target_gmb);
        
        % Gimbal torque PD control
        torque_cmd = consts.JT * (-ctrl.gain_p_gimbal_inv * err_gmb - ctrl.gain_d_gimbal_inv * spin_gmb);
        torque_cmd = bound_val(torque_cmd, -ctrl.cap_torque_inv, ctrl.cap_torque_inv);
        
        % Check if the gimbal has reached the commanded position yet
        if abs(err_gmb) < ctrl.tol_gimbal_inv && abs(spin_gmb) < ctrl.tol_spin_gimbal_inv
            thrust_cmd = ctrl.scale_thrust_inv_rdy * thrust_hover; 
            if vel_z < -25
                thrust_cmd = ctrl.scale_thrust_inv_fall * thrust_hover; 
            end
        else
            thrust_cmd = ctrl.scale_thrust_inv_pos * thrust_hover; 
        end
        
        thrust_cmd = bound_val(thrust_cmd, consts.min.fT, consts.max.fT);
        u = [thrust_cmd; torque_cmd];
        return; % Exit the function early. We don't care about normal guidance right now.
    end
 
    % ===============================================================
    % 5. BODY ATTITUDE CONTROL (THETA)
    % Translate desired body angle into a desired angular acceleration.
    % ===============================================================
    if is_recovering
        % Time-optimal braking logic for heavy spins
        err_tilt = tilt_wrap;
        % Calculate max angular acceleration the engine can produce at this exact moment
        max_ang_accel = consts.L * consts.gamma * sin(ctrl.cap_gimbal_rec) ...
                     * max(thrust_cmd, consts.min.fT) / inertia;
                     
        is_righting     = (sign(spin_tilt) * sign(err_tilt)) < 0; 
        is_overshooting = spin_tilt^2 > 2 * max_ang_accel * abs(err_tilt) * ctrl.margin_brake_rec;
        
        if is_righting && is_overshooting
            % Jam the brakes! Apply maximum opposite acceleration.
            target_ang_accel = sign(err_tilt) * max_ang_accel;         
        else
            % Standard recovery PD to gently return upright
            target_ang_accel = -ctrl.gain_p_tilt_rec * err_tilt ... 
                               -ctrl.gain_d_tilt_rec * spin_tilt;
            target_ang_accel = bound_val(target_ang_accel, -max_ang_accel, max_ang_accel);
        end
        
        active_cap_gmb    = ctrl.cap_gimbal_rec;
        active_gain_p_gmb = ctrl.gain_p_gimbal_rec;
        active_gain_d_gmb = ctrl.gain_d_gimbal_rec;
    else
        % Normal Flight: Sliding Mode Control (SMC) for highly robust angle tracking
        err_tilt         = wrap_angle(tilt_wrap - target_tilt);
        smc_surface_tilt = spin_tilt + ctrl.smc_lambda_tilt * err_tilt; 
        
        % PD control + SMC nonlinear "kick" 
        target_ang_accel = -ctrl.gain_p_tilt * err_tilt - ctrl.gain_d_tilt * spin_tilt ...
                           -ctrl.smc_eta_tilt * saturate_val(smc_surface_tilt / ctrl.smc_phi_tilt);
                   
        active_cap_gmb    = ctrl.cap_gimbal_norm;
        active_gain_p_gmb = ctrl.gain_p_gimbal;
        active_gain_d_gmb = ctrl.gain_d_gimbal;
    end
 
    % ===============================================================
    % 6. GIMBAL TORQUE CONTROL (PSI)
    % Map the desired body acceleration to a gimbal angle, then apply torque.
    % ===============================================================
    target_ang_accel = bound_val(target_ang_accel, -ctrl.cap_ang_accel, ctrl.cap_ang_accel);
    
    % Inverse dynamics mapping to find exactly where the gimbal needs to be
    cmd_sin_gmb = -inertia * target_ang_accel / (consts.L * consts.gamma * max(thrust_cmd, consts.min.fT));
    cmd_sin_gmb = bound_val(cmd_sin_gmb, -sin(active_cap_gmb), sin(active_cap_gmb));
    target_gmb  = asin(cmd_sin_gmb);
 
    % PD controller to physically swing the gimbal
    err_gmb    = wrap_angle(gmb_wrap - target_gmb);
    torque_cmd = consts.JT * (-active_gain_p_gmb * err_gmb - active_gain_d_gmb * spin_gmb);
    torque_cmd = bound_val(torque_cmd, -consts.max.tau, consts.max.tau);
 
    % Final output vector [Thrust; Torque]
    u = [thrust_cmd; torque_cmd];
end
 
% ===============================================================
% HELPER FUNCTIONS
% ===============================================================
function y = saturate_val(x),    y = bound_val(x, -1, 1);       end % Saturation function for Sliding Mode
function y = bound_val(x, a, b), y = min(max(x,a), b);          end % Limits a value between bounds 'a' and 'b'
function a = wrap_angle(a),      a = atan2(sin(a), cos(a));     end % Wraps an angle to be strictly between -pi and pi