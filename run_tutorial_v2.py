# import opencor as oc
import numpy as np
import os
from opencor_helper import SimulationHelper
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
working_dir = os.path.join(os.path.dirname(__file__))
from scipy.optimize import approx_fprime

# Modify the file path for the model you want to run
file_path = os.path.join(working_dir, 'example_models/3compartment.cellml')

# where you want your outputs to be saved
output_file_path = "outputs"

if not os.path.exists(output_file_path):
    os.makedirs(output_file_path)

# time to run the simulation to reach steady state (to reach the time where you want to evaluate outputs)
pre_time = 20

# Amount of simulation that you care about
sim_time = 2

# the output time step
dt = 0.01

# Choose parameter names that you want to vary
param_names = ['heart/q_lv_init', 'venous_svc/C']

# choose the values of the initial guess for parameter identification
param_vals_current = [1.8e-3, 1.1e-6]
param_vals_mins = np.array([0.5e-3, 1e-6])
param_vals_maxs = np.array([2e-3  , 3e-6])
param_ranges = param_vals_maxs - param_vals_mins

norm_param_current = (param_vals_current - param_vals_mins) / param_ranges

param_vals_history = []

output_names = ['aortic_root/u']
ground_truth = 12000

# run param_id until your cost decreases below this value
cost_tolerance = 1e-3
# maximum number of iterations
max_iter = 100 

# this sets up the simulation object for your cellml model
sim_object = SimulationHelper(file_path, dt, sim_time, solver_info={'MaximumStep':0.001, 'MaximumNumberOfSteps':500000}, pre_time=pre_time)

def run_and_get_results(param_vals):
    sim_object.set_param_vals(param_names, param_vals)
    sim_object.reset_states()
    sim_object.run()
    
    y = sim_object.get_results(output_names)
    t = sim_object.tSim - pre_time
    return y, t

def squared_cost(y, ground_truth):
    # simple squared percentage error cost function
    cost = np.sum(((np.mean(y) - ground_truth)/ground_truth)**2)
    return cost

##!!!!! CREATE A NEW COST FUNCTION HERE

def cost_function_minmax(norm_params):

    actual_params = norm_params * param_ranges + param_vals_mins

    outputs, _ = run_and_get_results(actual_params)

    return squared_cost(outputs, ground_truth)


##!!!!!

def random_walk_take_step(param_vals, step_weighting = 0.1):
    new_param_vals = np.zeros(len(param_vals))
    for II in range(len(param_vals)):
        new_param_vals[II] = param_vals[II] + step_weighting*np.random.randn()*(param_vals_maxs[II] - param_vals_mins[II])

        # if param val is outside of the range, set it to the limit
        if new_param_vals[II] > param_vals_maxs[II]:
            new_param_vals[II] = param_vals_maxs[II]
        if new_param_vals[II] < param_vals_mins[II]:
            new_param_vals[II] = param_vals_mins[II]
    
    return new_param_vals

##!!!!! CREATE A NEW FUNCTION FOR STEPPING THROUGH PARAMETER VALUES HERE

def take_gradient_descent(norm_params, learning_rate = 0.1, epsilon=1e-3):

    grad = approx_fprime(norm_params, cost_function_minmax, epsilon)
    new_norm_param = norm_params - learning_rate * grad
    new_norm_param = np.clip(new_norm_param, 0, 1)

    return new_norm_param

##!!!!!

def plot_simulation_and_save_figure(param_vals, name):
    # plot the model outputs before optimisation
    outputs, t = run_and_get_results(param_vals)
    outputs = np.squeeze(outputs)

    plt.figure(figsize=(10, 6))
    plt.plot(t, outputs, label='Uncalibrated simulation - (trace)', color='b', linewidth=2)
    plt.axhline(y=ground_truth, color='r', linestyle = '--', label='Ground truth')
    plt.axhline(y=np.mean(outputs), color='r', label='Ground truth', alpha=0.6)

    plt.xlabel("Time (s)")
    plt.ylabel(output_names[0])
    plt.legend()
    plt.grid(True, alpha=0.3)

    fig_name = os.path.join(output_file_path, name)
    plt.savefig(fig_name)
    # DO NOT use plt.show()
    print(f"Plot saved to: {fig_name}")

plot_simulation_and_save_figure(param_vals_current, "pre_calib_plot.png")

# intialise cost to something big
cost = 9999
best_cost = cost
iter_idx = 0
while cost > cost_tolerance and iter_idx < max_iter:

    outputs, t = run_and_get_results(param_vals_current)

    # You can make a new cost function and use it here 
    # cost = squared_cost(outputs, ground_truth)
    cost = cost_function_minmax(norm_param_current)


    if (cost < best_cost):
        best_cost = cost
        # save best fit param vals in history list
        best_param = norm_param_current * param_ranges + param_vals_mins
        param_vals_history.append(best_param)

    else:
        # if the cost was worse (higher) move back to the best param values so far
        # param_vals_current = param_vals_history[-1]
        norm_param_current = param_vals_history[-1]
        pass

    print(f"Iteration {iter_idx} best cost is :  {best_cost}, with param vals {best_param}")

    # here is where you can implement any scheme for stepping through parameter guesses
    # Currently we implement a very naive random walk that should be improved
    # param_vals_current = random_walk_take_step(param_vals_current)
    norm_param_current = take_gradient_descent(norm_param_current, learning_rate=1)

    iter_idx += 1

print(f"Finished after {iter_idx} iterations")
print(f"Best cost is {best_cost}")
print(f"Best parameters are {best_param}")

# Create plots of your best fit compared to the ground truth
plot_simulation_and_save_figure(best_param, "best_fit_plot.png")


# # import opencor as oc
# import numpy as np
# import os
# from opencor_helper import SimulationHelper
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# from scipy.optimize import approx_fprime

# working_dir = os.path.join(os.path.dirname(__file__))

# # Modify the file path for the model you want to run
# file_path = os.path.join(working_dir, 'example_models/3compartment.cellml')

# # where you want your outputs to be saved
# output_file_path = "outputs"

# if not os.path.exists(output_file_path):
#     os.makedirs(output_file_path)

# # time to run the simulation to reach steady state (to reach the time where you want to evaluate outputs)
# pre_time = 20

# # Amount of simulation that you care about
# sim_time = 2

# # the output time step
# dt = 0.01

# # Choose parameter names that you want to vary
# param_names = ['heart/q_lv_init', 'venous_svc/C']

# # choose the values of the initial guess for parameter identification
# param_vals_current = [1.8e-3, 1.1e-6]
# param_vals_mins = np.array([0.5e-3, 1e-6])
# param_vals_maxs = np.array([2e-3  , 3e-6])
# param_range = param_vals_maxs - param_vals_mins
# param_vals_history = []

# norm_params_current = (param_vals_current - param_vals_mins) / param_range

# output_names = ['aortic_root/u']
# ground_truth = 12000

# # run param_id until your cost decreases below this value
# cost_tolerance = 0.001
# # maximum number of iterations
# max_iter = 100 

# # this sets up the simulation object for your cellml model
# sim_object = SimulationHelper(file_path, dt, sim_time, 
#                               solver_info={'MaximumStep':0.001, 'MaximumNumberOfSteps':500000}, 
#                               pre_time=pre_time)

# def run_and_get_results(param_vals):
#     sim_object.set_param_vals(param_names, param_vals)
#     sim_object.reset_states()
#     sim_object.run()
    
#     y = sim_object.get_results(output_names)
#     t = sim_object.tSim - pre_time
#     return y, t

# def squared_cost(y, ground_truth):
#     # simple squared percentage error cost function
#     cost = np.sum(((np.mean(y) - ground_truth)/ground_truth)**2)
#     return cost

# # ##!!!!! CREATE A NEW COST FUNCTION HERE
# def cost_function_minmax(norm_params):
#     # Denormalize: Scale 0-1 back to original units
#     actual_params = norm_params * param_range + param_vals_mins
    
#     # Run simulation
#     outputs, _ = run_and_get_results(actual_params)
    
#     # Return scalar cost
#     return squared_cost(outputs, ground_truth)
# ##!!!!!

# def random_walk_take_step(param_vals, step_weighting = 0.1):
#     new_param_vals = np.zeros(len(param_vals))
#     for II in range(len(param_vals)):
#         new_param_vals[II] = param_vals[II] + step_weighting*np.random.randn()*(param_vals_maxs[II] - param_vals_mins[II])

#         # if param val is outside of the range, set it to the limit
#         if new_param_vals[II] > param_vals_maxs[II]:
#             new_param_vals[II] = param_vals_maxs[II]
#         if new_param_vals[II] < param_vals_mins[II]:
#             new_param_vals[II] = param_vals_mins[II]
    
#     return new_param_vals

# ##!!!!! CREATE A NEW FUNCTION FOR STEPPING THROUGH PARAMETER VALUES HERE

# # 3. GRADIENT DESCENT LOGIC
# def take_minmax_step(norm_params, learning_rate=0.1):
#     # Use a standard epsilon (1% of the 0-1 range)
#     epsilon = 1e-3
    
#     # Calculate gradient on the 0-1 scale
#     grad = approx_fprime(norm_params, cost_function_minmax, epsilon)    
#     # Update: Move opposite to the gradient
#     new_norm_params = norm_params - learning_rate * grad
    
#     # Hard clamp to [0, 1] so we never exceed your mins/maxs
#     new_norm_params = np.clip(new_norm_params, 0, 1)
    
#     return new_norm_params


# ##!!!!!

# ## Before calibration
# outputs_pre, t_pre = run_and_get_results(param_vals_current)
# outputs_pre = np.squeeze(outputs_pre)
# plt.figure(figsize=(10, 6))

# # Plot the simulated output (assuming the first output name is what you want to visualize)
# plt.plot(t_pre, outputs_pre, label='Uncalibrated Simulation - (trace)', color='blue', linewidth=2)
# plt.axhline(y=ground_truth, color='red', linestyle='--', label='Ground Truth Target')
# plt.axhline(y=np.mean(outputs_pre), color='red', alpha=0.6, linestyle='-', label='Uncalibrated Simulation - (Mean)')

# # Add labels and styling
# plt.xlabel('Time (s)', fontsize=12)
# plt.ylabel(output_names[0], fontsize=12)
# plt.legend()
# plt.grid(True, alpha=0.3)

# # 3. Save the plot to the outputs directory
# plot_filename = os.path.join(output_file_path, 'before_calib_plot.png')
# plt.savefig(plot_filename)
# print(f"Plot saved to: {plot_filename}")

# # intialise cost to something big
# cost = 9999
# best_cost = cost
# iter_idx = 0
# while cost > cost_tolerance and iter_idx < max_iter:

#     outputs, t = run_and_get_results(param_vals_current)

#     # You can make a new cost function and use it here 
#     # cost = squared_cost(outputs, ground_truth)
#     cost = cost_function_minmax(norm_params_current)

#     if (cost < best_cost):
#         best_cost = cost
#         # save best fit param vals in history list
#         best_actual = norm_params_current * param_range + param_vals_mins
#         param_vals_history.append(best_actual)

#     else:
#         # if the cost was worse (higher) move back to the best param values so far
#         norm_params_current = param_vals_history[-1]
#         pass

#     print(f"Iteration {iter_idx} best cost is :  {best_cost}, with param vals {best_actual}")

#     # here is where you can implement any scheme for stepping through parameter guesses
#     # Currently we implement a very naive random walk that should be improved
#     # param_vals_current = random_walk_take_step(param_vals_current)
#     norm_params_current = take_minmax_step(norm_params_current, learning_rate=1)


#     iter_idx += 1

# print(f"Finished after {iter_idx} iterations")
# print(f"Best cost is {best_cost}")
# print(f"Best parameters are {best_actual}")

# # Create plots of your best fit compared to the ground truth

# best_outputs, t_final = run_and_get_results(best_actual)
# best_outputs = np.squeeze(best_outputs)
# plt.figure(figsize=(10, 6))

# # Plot the simulated output (assuming the first output name is what you want to visualize)
# plt.plot(t_final, best_outputs, label='Best Fit Simulation - (trace)', color='blue', linewidth=2)
# plt.axhline(y=ground_truth, color='red', linestyle='--', label='Ground Truth Target')
# plt.axhline(y=np.mean(best_outputs), color='red', alpha=0.6, linestyle='-', label='Best Fit Simulation - (Mean)')

# # Add labels and styling
# plt.title(f'Parameter Identification Result\nFinal Cost: {best_cost:.6f}', fontsize=14)
# plt.xlabel('Time (s)', fontsize=12)
# plt.ylabel(output_names[0], fontsize=12)
# plt.legend()
# plt.grid(True, alpha=0.3)

# # 3. Save the plot to the outputs directory
# plot_filename = os.path.join(output_file_path, 'best_fit_plot.png')
# plt.savefig(plot_filename)
# print(f"Plot saved to: {plot_filename}")
