import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import time
import pandas as pd
from tqdm import tqdm
import os
import gc  # Added for garbage collection

# Set random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Use double precision for stability
tf.keras.backend.set_floatx('float64')

# Enhanced Neural Network Model with boundary layer focus
class BoundaryLayerPINN(tf.keras.Model):
    def _init_(self, eps):
        if eps <= 0:
            raise ValueError("epsilon must be positive")
        super(BoundaryLayerPINN, self)._init_()
        self.eps = tf.constant(eps, dtype=tf.float64)  # Store epsilon as a constant
        
        # Initial feature transformation
        self.transform = tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64)
        
        # Residual blocks with skip connections
        self.res_block1 = tf.keras.Sequential([
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64),
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64)
        ])
        self.res_block2 = tf.keras.Sequential([
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64),
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64)
        ])
        self.res_block3 = tf.keras.Sequential([
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64),
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64)
        ])
        
        # Boundary layer enhancement
        self.boundary_layer = tf.keras.Sequential([
            tf.keras.layers.Dense(200, activation='tanh', dtype=tf.float64),
            tf.keras.layers.Dense(200, activation='tanh', dtype=tf.float64),
            tf.keras.layers.Dense(100, activation='tanh', dtype=tf.float64)
        ])
        
        self.output_layer = tf.keras.layers.Dense(1, activation=None, dtype=tf.float64)
        
    def call(self, inputs):
        x, t = inputs
        if x.shape != t.shape:
            raise ValueError("x and t must have the same shape")
            
        # Create feature: (1-x)/ε to help with boundary layer at x=1
        boundary_feature = (1 - x) / self.eps
        
        # Combine inputs
        xt = tf.concat([x, t, boundary_feature], axis=1)
        
        # Initial transformation
        h = self.transform(xt)
        
        # Residual blocks
        h = h + self.res_block1(h)
        h = h + self.res_block2(h)
        h = h + self.res_block3(h)
        
        # Boundary layer enhancement
        boundary_output = self.boundary_layer(tf.concat([x, boundary_feature], axis=1))
        h = tf.concat([h, boundary_output], axis=1)
        
        return self.output_layer(h)

# Compute derivatives for time-dependent PDE with resource management
def compute_derivatives(model, x, t):
    if x.shape != t.shape:
        raise ValueError("x and t must have the same shape")
        
    with tf.GradientTape(persistent=True) as outer_tape:
        outer_tape.watch([x, t])
        with tf.GradientTape(persistent=True) as inner_tape:
            inner_tape.watch([x, t])
            u = model([x, t])
        # Compute first derivatives
        u_x = inner_tape.gradient(u, x)
        u_t = inner_tape.gradient(u, t)
    # Compute second derivatives
    u_xx = outer_tape.gradient(u_x, x)
    
    # Explicitly delete tapes to free resources
    del inner_tape, outer_tape
    return u, u_x, u_xx, u_t

# Advanced sampling strategy for boundary layers
def boundary_layer_sampling(K, eps):
    # Spatial sampling - exponential near boundaries
    spatial_samples = np.zeros(K)
    
    # 60% near boundary layer (x=1)
    boundary_size = int(0.6 * K)
    u_x_boundary = np.random.uniform(0, 1, boundary_size)
    spatial_samples[:boundary_size] = 1 - eps * np.log(1 + (np.exp(1/(2*eps)) - 1) * u_x_boundary)
    
    # 30% near x=0 (increased from 20%)
    near_zero_size = int(0.3 * K)
    spatial_samples[boundary_size:boundary_size+near_zero_size] = np.random.uniform(
        0, min(0.2, 10*eps), near_zero_size)
    
    # 10% uniform in the domain (reduced from 20%)
    uniform_size = K - boundary_size - near_zero_size
    spatial_samples[boundary_size+near_zero_size:] = np.random.uniform(0, 1, uniform_size)
    
    # Temporal sampling - focus on initial condition
    temporal_samples = np.zeros(K)
    
    # 70% near t=0 (exponential decay)
    initial_size = int(0.7 * K)
    u_t_initial = np.random.uniform(0, 1, initial_size)
    temporal_samples[:initial_size] = -np.log(1 - u_t_initial * (1 - np.exp(-3)))
    
    # 30% uniform in the domain
    temporal_samples[initial_size:] = np.random.uniform(0, 1, K - initial_size)
    
    return (tf.constant(spatial_samples, dtype=tf.float64)[:, None],
            tf.constant(temporal_samples, dtype=tf.float64)[:, None])

# Define g(x,t) with enhanced stability
def g_x_t(x, t, eps):
    eps_tf = tf.constant(eps, dtype=tf.float64)
    pi = tf.constant(np.pi, dtype=tf.float64)
    
    # Handle very small epsilon with Taylor expansion
    if eps < 1e-5:
        return tf.zeros_like(x)
    
    # Precompute exponential terms safely
    exp_minus = tf.exp(-1/eps_tf)
    denom = 1.0 - exp_minus + tf.keras.backend.epsilon()
    
    # Safer exponent handling with clipping
    exp_arg = -(1.0 - x) / eps_tf
    safe_exp = tf.exp(tf.clip_by_value(exp_arg, -100.0, 80.0))  # Increased upper bound
    
    # Steady-state solution components
    A_x = (1.0 - safe_exp) / denom
    B_x = tf.cos(pi * x / 2.0)
    u_steady = A_x - B_x
    
    # Steady-state forcing function
    term1_coeff = (-x + x**2) / (eps_tf * denom)
    term1 = term1_coeff * safe_exp
    term2 = (pi / 2.0) * (1.0 + x - x**2) * tf.sin(pi * x / 2.0)
    term3 = -(eps_tf * pi**2 / 4.0) * tf.cos(pi * x / 2.0)
    f_x_val = term1 + term2 + term3
    
    # Time-dependent forcing function
    return tf.exp(-t) * (f_x_val - u_steady)

# Adaptive loss weighting
def loss_function(model, x_int, t_int, x_ic, t_ic, x_bc0, t_bc0, x_bc1, t_bc1, eps):
    # Convert epsilon to TensorFlow constant
    eps_tf = tf.constant(eps, dtype=tf.float64)
    
    # Interior residual
    u, u_x, u_xx, u_t = compute_derivatives(model, x_int, t_int)
    g_val = g_x_t(x_int, t_int, eps)
    pde_residual = u_t - eps_tf * u_xx + (1 + x_int * (1 - x_int)) * u_x - g_val
    interior_loss = tf.reduce_mean(tf.square(pde_residual))
    
    # Initial condition (t=0)
    u_ic = model([x_ic, t_ic])
    q_x = exact_solution_steady(x_ic, eps)
    ic_loss = tf.reduce_mean(tf.square(u_ic - q_x))
    
    # Boundary conditions (x=0 and x=1)
    u_bc0 = model([x_bc0, t_bc0])
    u_bc1 = model([x_bc1, t_bc1])
    bc_loss = tf.reduce_mean(tf.square(u_bc0)) + tf.reduce_mean(tf.square(u_bc1))
    
    # Adaptive weighting - focus on boundary layer for small epsilon
    boundary_weight = tf.minimum(tf.constant(1000.0, dtype=tf.float64), 
                               tf.constant(1.0, dtype=tf.float64) / (eps_tf + tf.constant(1e-10, dtype=tf.float64)))
    total_loss = interior_loss + boundary_weight * (ic_loss + bc_loss)
    
    return total_loss, interior_loss, ic_loss, bc_loss, pde_residual

# Adaptive mesh refinement function with memory optimization
def adaptive_resample(model, x_current, t_current, eps, num_new_points, candidate_multiplier=5):
    """Resamples points based on PDE residual magnitude"""
    # Cap candidate size to prevent memory explosion
    candidate_size = min(candidate_multiplier * num_new_points, 100000)
    candidate_x, candidate_t = boundary_layer_sampling(candidate_size, eps)
    
    # Compute PDE residuals in batches to save memory
    batch_size = 5000
    residuals = []
    for i in range(0, candidate_size, batch_size):
        x_batch = candidate_x[i:i+batch_size]
        t_batch = candidate_t[i:i+batch_size]
        
        # Compute residuals without persistent tapes
        with tf.GradientTape() as outer_tape:
            outer_tape.watch([x_batch, t_batch])
            with tf.GradientTape() as inner_tape:
                inner_tape.watch([x_batch, t_batch])
                u = model([x_batch, t_batch])
            u_x, u_t = inner_tape.gradient(u, [x_batch, t_batch])
        u_xx = outer_tape.gradient(u_x, x_batch)
        
        g_val = g_x_t(x_batch, t_batch, eps)
        batch_residuals = tf.abs(u_t - eps * u_xx + (1 + x_batch*(1 - x_batch)) * u_x - g_val)
        residuals.append(batch_residuals.numpy().flatten())
    
    residual_values = np.concatenate(residuals)
    top_indices = np.argsort(residual_values)[-num_new_points:]
    
    new_x = candidate_x.numpy()[top_indices]
    new_t = candidate_t.numpy()[top_indices]
    
    # Merge with existing points
    updated_x = np.vstack([x_current.numpy(), new_x])
    updated_t = np.vstack([t_current.numpy(), new_t])
    
    return (tf.constant(updated_x, dtype=tf.float64),
            tf.constant(updated_t, dtype=tf.float64),
            residual_values.max(),
            residual_values[top_indices].mean())

# Extended training function with adaptive mesh refinement
def train_pinn(model, eps, K=20000, max_epochs=50000):
    print(f"\n{'='*60}\nTraining model for ε={eps} with {max_epochs} epochs\n{'='*60}")
    print(f"Network Architecture: ")
    model.summary()
    
    # Create results directory
    results_dir = f"results_eps{eps}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Open error log file
    error_log = open(f"{results_dir}/error_metrics.csv", "w")
    error_log.write("epoch,total_loss,interior_loss,ic_loss,bc_loss,val_loss,bl_error,points_count\n")
    
    # Generate training data with boundary layer focus
    x_int, t_int = boundary_layer_sampling(K, eps)
    
    # Initial condition (t=0)
    x_ic, _ = boundary_layer_sampling(K//2, eps)
    t_ic = tf.zeros_like(x_ic)
    
    # Boundary conditions
    x_bc0 = tf.zeros((K//4, 1), dtype=tf.float64)
    t_bc0 = tf.random.uniform((K//4, 1), 0, 1, dtype=tf.float64)
    x_bc1 = tf.ones((K//4, 1), dtype=tf.float64)
    t_bc1 = tf.random.uniform((K//4, 1), 0, 1, dtype=tf.float64)
    
    # Optimizer with adaptive learning rate
    lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
        boundaries=[10000, 30000],
        values=[0.001, 0.0005, 0.0001]
    )
    optimizer = tf.keras.optimizers.Adam(lr_schedule)
    
    # Training metrics
    train_loss = tf.keras.metrics.Mean(name='train_loss')
    int_loss = tf.keras.metrics.Mean(name='interior_loss')
    ic_loss_metric = tf.keras.metrics.Mean(name='ic_loss')
    bc_loss_metric = tf.keras.metrics.Mean(name='bc_loss')
    
    # Create validation set (optimized size)
    x_val = tf.random.uniform((1000, 1), 0, 1, dtype=tf.float64)
    t_val = tf.random.uniform((1000, 1), 0, 1, dtype=tf.float64)
    
    # Adaptive training parameters
    resample_interval = 2500  # More frequent resampling
    resample_fraction = 0.1   # Add fewer points each time
    num_resamples = max_epochs // resample_interval
    
    # Training history
    history = {
        'epoch': [],
        'total_loss': [],
        'interior_loss': [],
        'ic_loss': [],
        'bc_loss': [],
        'val_loss': [],
        'points_added': [],
        'max_residual': [],
        'mean_residual': [],
        'points_count': [],
        'bl_error': []
    }
    
    # Training loop
    start_time = time.time()
    print(f"Initial training points: {len(x_int)}")
    
    for resample_step in range(num_resamples + 1):
        epoch_start = resample_step * resample_interval
        epoch_end = min((resample_step + 1) * resample_interval, max_epochs)
        
        for epoch in range(epoch_start, epoch_end):
            with tf.GradientTape() as tape:
                total_loss, interior, ic_loss_val, bc_loss_val, pde_residual = loss_function(
                    model, x_int, t_int, x_ic, t_ic, x_bc0, t_bc0, x_bc1, t_bc1, eps)
            
            grads = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            
            # Update metrics
            train_loss(total_loss)
            int_loss(interior)
            ic_loss_metric(ic_loss_val)
            bc_loss_metric(bc_loss_val)
            
            # Validation and logging
            if epoch % 1000 == 0 or epoch == epoch_end - 1:
                # Compute validation loss using exact solution
                u_val_pred = model([x_val, t_val])
                u_val_exact = exact_solution_time(x_val.numpy(), t_val.numpy(), eps)
                val_loss = tf.reduce_mean(tf.square(u_val_pred - u_val_exact))
                
                # Calculate boundary layer error
                sample_x = tf.constant([0.99], dtype=tf.float64)[:, None]
                sample_t = tf.constant([0.5], dtype=tf.float64)[:, None]
                sample_pred = model([sample_x, sample_t]).numpy()[0][0]
                sample_exact = exact_solution_time(sample_x.numpy()[0][0], sample_t.numpy()[0][0], eps)
                sample_error = abs(sample_pred - sample_exact)
                
                print(f"Epoch {epoch:5d}: T.Loss = {train_loss.result():.3e}, "
                      f"V.Loss = {val_loss:.3e}, "
                      f"Int = {int_loss.result():.3e}, "
                      f"IC = {ic_loss_metric.result():.3e}, "
                      f"BC = {bc_loss_metric.result():.3e}, "
                      f"BL Error = {sample_error:.3e}, "
                      f"Points = {len(x_int)}")
                
                # Record history
                history['epoch'].append(epoch)
                history['total_loss'].append(train_loss.result().numpy())
                history['interior_loss'].append(int_loss.result().numpy())
                history['ic_loss'].append(ic_loss_metric.result().numpy())
                history['bc_loss'].append(bc_loss_metric.result().numpy())
                history['val_loss'].append(val_loss.numpy())
                history['bl_error'].append(sample_error)
                history['points_count'].append(len(x_int))
                
                # Write to error log
                error_log.write(f"{epoch},{train_loss.result().numpy():.6e},{int_loss.result().numpy():.6e},"
                                f"{ic_loss_metric.result().numpy():.6e},{bc_loss_metric.result().numpy():.6e},"
                                f"{val_loss.numpy():.6e},{sample_error:.6e},{len(x_int)}\n")
                error_log.flush()
                
                # Reset metrics
                train_loss.reset_state()
                int_loss.reset_state()
                ic_loss_metric.reset_state()
                bc_loss_metric.reset_state()
                
                # Periodic garbage collection
                if epoch % 5000 == 0:
                    tf.keras.backend.clear_session()
                    gc.collect()
        
        # Adaptive resampling
        if resample_step < num_resamples:
            num_new_points = int(resample_fraction * len(x_int))
            prev_count = len(x_int)
            x_int, t_int, max_residual, mean_residual = adaptive_resample(
                model, x_int, t_int, eps, num_new_points)
            
            print(f"\nResampled at epoch {epoch_end-1}: "
                  f"Added {len(x_int) - prev_count} points (Total: {len(x_int)}), "
                  f"Max Residual: {max_residual:.3e}, Mean Residual: {mean_residual:.3e}")
            
            # Record resampling info
            history['points_added'].append(len(x_int) - prev_count)
            history['max_residual'].append(max_residual)
            history['mean_residual'].append(mean_residual)
        else:
            history['points_added'].append(0)
            history['max_residual'].append(0)
            history['mean_residual'].append(0)
    
    # Final evaluation
    u_val_pred = model([x_val, t_val])
    u_val_exact = exact_solution_time(x_val.numpy(), t_val.numpy(), eps)
    final_loss = tf.reduce_mean(tf.square(u_val_pred - u_val_exact))
    
    print(f"\n{'='*60}")
    print(f"Training completed for ε={eps} in {(time.time()-start_time)/60:.1f} minutes")
    print(f"Final Validation Loss: {final_loss.numpy():.4e}")
    print(f"Total Training Points: {len(x_int)}")
    print(f"Resampling Steps: {num_resamples}, Points Added: {len(x_int) - K}")
    print(f"Boundary Layer Error at (0.99, 0.5): {history['bl_error'][-1]:.4e}")
    
    # Close error log
    error_log.close()
    
    # Save final solution errors
    with open(f"{results_dir}/final_errors.txt", "w") as f:
        f.write(f"Final Validation Loss: {final_loss.numpy():.4e}\n")
        f.write(f"Boundary Layer Error: {history['bl_error'][-1]:.4e}\n")
        f.write(f"Total Training Points: {len(x_int)}\n")
        f.write(f"Points Added: {len(x_int) - K}\n")
    
    return model, history

# Steady-state exact solution with enhanced stability
def exact_solution_steady(x, eps):
    x = np.asarray(x)
    if eps < 1e-10:
        return -np.cos(np.pi * x / 2)
    
    # Vectorized operations
    exp_minus = np.exp(-1/eps)
    denom = 1 - exp_minus + 1e-15  # Avoid division by zero
    
    exp_arg = -(1 - x) / eps
    safe_exp = np.zeros_like(x)
    mask = exp_arg > -700  # Avoid underflow
    safe_exp[mask] = np.exp(exp_arg[mask])
    
    term1 = (1 - safe_exp) / denom
    term2 = np.cos(np.pi * x / 2)
    return term1 - term2

# Time-dependent exact solution
def exact_solution_time(x, t, eps):
    return np.exp(-t) * exact_solution_steady(x, eps)

# Compute errors
def compute_errors(model, x_test, t_test, eps):
    x_tf = tf.constant(x_test, dtype=tf.float64)[:, None]
    t_tf = tf.constant(t_test, dtype=tf.float64)[:, None]
    u_pred = model([x_tf, t_tf]).numpy().flatten()
    u_exact = exact_solution_time(x_test, t_test, eps)
    return np.sqrt(np.mean((u_exact - u_pred) ** 2)), u_pred

# Plot solutions with detailed analysis
def plot_solutions(epsilons, times=[0.0]):
    # Create master error file
    master_log = open("all_errors_summary.csv", "w")
    master_log.write("epsilon,time,l2_error\n")
    
    plt.figure(figsize=(15, 10))
    x_plot = np.linspace(0, 1, 500)
    line_styles = ['-', '--', '-.', ':']
    colors = ['blue', 'red', 'green', 'purple']
    
    error_data = {}
    all_history = {}
    
    for eps_idx, eps in enumerate(epsilons):
        # Train model for this epsilon
        print(f"\n{'#'*60}\nTraining for ε={eps}\n{'#'*60}")
        model = BoundaryLayerPINN(eps)
        model, history = train_pinn(model, eps, max_epochs=30000)
        all_history[eps] = history
        
        error_data[eps] = {}
        
        # Save solution errors for each time point
        with open(f"results_eps{eps}/solution_errors.csv", "w") as f:
            f.write("time,l2_error\n")
            for time_idx, t_val in enumerate(times):
                # Prepare plot data
                t_plot = np.full_like(x_plot, t_val)
                
                # Compute predictions and exact solution
                l2_error, u_pinn = compute_errors(model, x_plot, t_plot, eps)
                u_exact = exact_solution_time(x_plot, t_plot, eps)
                
                # Store error data
                error_data[eps][t_val] = l2_error
                f.write(f"{t_val},{l2_error:.6e}\n")
                master_log.write(f"{eps},{t_val},{l2_error:.6e}\n")
                
                # Plot
                plt.plot(x_plot, u_pinn, linestyle=line_styles[time_idx], 
                         linewidth=2.5, color=colors[eps_idx],
                         label=f'PINN ε={eps},  (L2={l2_error:.2e})')
                plt.plot(x_plot, u_exact, linestyle=line_styles[time_idx], 
                         linewidth=1.5, color=colors[eps_idx], alpha=0.7,
                         label=f'Exact ε={eps}, ')
                
                # Plot boundary layer detail
                plt.figure(figsize=(10, 6))
                bl_mask = x_plot > 0.95
                plt.plot(x_plot[bl_mask], u_pinn[bl_mask], 'r-', linewidth=2, label=f'PINN ε={eps}')
                plt.plot(x_plot[bl_mask], u_exact[bl_mask], 'b--', linewidth=2, label=f'Exact ε={eps}')
                plt.title(f'Boundary Layer Detail (x≈1) at , ε={eps}')
                plt.xlabel('x')
                plt.ylabel('y(x,t)')
                plt.legend()
                plt.grid(True)
                plt.savefig(f'results_eps{eps}/boundary_layer_eps{eps}_t{t_val}.png')
                plt.close()
    
    # Close master log
    master_log.close()
    
    # Main plot formatting
    plt.title('T Singularly Perturbed ODE Solution', fontsize=16)
    plt.xlabel('x', fontsize=14)
    plt.ylabel('y(x,t)', fontsize=14)
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, alpha=0.2)
    plt.xlim(0, 1)
    plt.ylim(-1.2, 1.2)
    
    # Add error table
    error_text = "L2 Errors:\n"
    for eps in epsilons:
        error_text += f"{eps:.4f}"
        for t_val in times:
            error_text += f"\t{error_data[eps][t_val]:.2e}"
        error_text += "\n"
    
    plt.figtext(0.5, 0.01, error_text, ha='center', fontsize=10, 
                bbox={"facecolor":"white", "alpha":0.8, "pad":5})
    
    plt.savefig('td_pinn_solution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Plot training history
    for eps in epsilons:
        plt.figure(figsize=(15, 10))
        history = all_history[eps]
        
        # Loss components
        plt.subplot(2, 2, 1)
        plt.semilogy(history['epoch'], history['total_loss'], 'k-', label='Total Loss')
        plt.semilogy(history['epoch'], history['interior_loss'], 'r-', label='Interior Loss')
        plt.semilogy(history['epoch'], history['ic_loss'], 'g-', label='IC Loss')
        plt.semilogy(history['epoch'], history['bc_loss'], 'b-', label='BC Loss')
        plt.semilogy(history['epoch'], history['val_loss'], 'm--', label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Training History (ε={eps})')
        plt.legend()
        plt.grid(True)
        
        # Point growth
        plt.subplot(2, 2, 2)
        plt.plot(history['epoch'], history['points_count'], 'b-o')
        plt.xlabel('Epoch')
        plt.ylabel('Training Points')
        plt.title('Adaptive Point Growth')
        plt.grid(True)
        
        # Boundary layer error
        plt.subplot(2, 2, 3)
        plt.semilogy(history['epoch'], history['bl_error'], 'r-o')
        plt.xlabel('Epoch')
        plt.ylabel('Boundary Layer Error')
        plt.title('Error ')
        plt.grid(True)
        
        # Residuals
        plt.subplot(2, 2, 4)
        valid_residuals = [r for r in history['max_residual'] if r > 0]
        epochs_residuals = [history['epoch'][i] for i, r in enumerate(history['max_residual']) if r > 0]
        plt.semilogy(epochs_residuals, valid_residuals, 'g-o', label='Max Residual')
        plt.semilogy(epochs_residuals, history['mean_residual'][1:], 'm-o', label='Mean Residual (New Points)')
        plt.xlabel('Epoch')
        plt.ylabel('Residual')
        plt.title('Residuals at Resampling')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'results_eps{eps}/training_history_eps{eps}.png', dpi=300)
        plt.show()
    
    return error_data, all_history

# Main execution
if __name__ == "__main__":
    # Configure GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth to avoid allocating all memory at once
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"{len(gpus)} Physical GPUs, {len(logical_gpus)} Logical GPUs")
        except RuntimeError as e:
            print(e)
    
    # Run for different epsilon values
    epsilons = [0.001]  # Focus on challenging case
    
    # Run the training and plotting
    error_results, history_data = plot_solutions(epsilons)
    
    # Save comprehensive error report
    with open("comprehensive_error_report.txt", "w") as report:
        report.write("Final Error Report:\n")
        for eps in epsilons:
            report.write(f"\nε = {eps}:\n")
            report.write(f"Total Training Points: {history_data[eps]['points_count'][-1]}\n")
            report.write(f"Points Added: {history_data[eps]['points_count'][-1] - 20000}\n")
            report.write(f"Resampling Steps: {len([p for p in history_data[eps]['points_added'] if p > 0])}\n")
            report.write("Final Losses:\n")
            report.write(f"  Total: {history_data[eps]['total_loss'][-1]:.4e}\n")
            report.write(f"  Interior: {history_data[eps]['interior_loss'][-1]:.4e}\n")
            report.write(f"  IC: {history_data[eps]['ic_loss'][-1]:.4e}\n")
            report.write(f"  BC: {history_data[eps]['bc_loss'][-1]:.4e}\n")
            report.write(f"  Validation: {history_data[eps]['val_loss'][-1]:.4e}\n")
            
            for t_val in [0.0]:
                report.write(f"  t={t_val}: L2 Error = {error_results[eps][t_val]:.4e}\n")
    
    print("All error metrics saved to files")