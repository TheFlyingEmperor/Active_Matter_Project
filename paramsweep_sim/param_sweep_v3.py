# -*- coding: utf-8 -*-
"""
Created on Fri Sep 18 10:36:57 2026

@author: ricod
"""

from pde import FieldCollection, PDEBase, ScalarField, PolarSymGrid, UnitGrid
import pde
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pde.visualization.movies import movie_multiple
from pathlib import Path
import itertools
from matplotlib import pyplot as plt

class IFN_Virus_Model(PDEBase):
    
    def __init__(self, 
                 Dv = 60, #microns^2/min
                 Di = 3000, #microns^2/min
                 V_bind = 1/3.3, #1/(PFU/um^3) #viral receptor Km
                 I0 = 1/0.9, #1/um^3 #IC50 of IFN
                 k_reset = 0.001, #1/min
                 k_death = 7*10**-4, #1/min
                 k_replication = 0.04, #PFU/um^3*min
                 k_enter = 0.3, #1/min; #diffusive lifetime about 2 mins
                 k_uptake = 2, #1/min
                 k_release = 1, #1/um^3*min
                 V_inf = 5*10**-3, #PFU/um^3; viral concentration needed to have 50% chance of infecting cell
                 bc = "neumann"):
        
        self.Dv = Dv
        self.Di = Di
        self.V_bind = V_bind
        self.I0 = I0
        self.k_reset = k_reset
        self.k_death = k_death
        self.k_replication = k_replication
        self.k_enter = k_enter
        self.k_uptake = k_uptake
        self.k_release = k_release
        self.V_inf = V_inf
        self.bc = bc
    
    def evolution_rate(self, state, t=0):
        rho_h, rho_i, rho_l, V, I = state
        
        P_infection = V/(self.V_inf + V) #can be thought of as "fractional occupancy" of cell antiviral proteins
        drho_h_dt = -self.k_enter*rho_h*(V/self.V_bind)*P_infection - self.k_uptake*(I/self.I0)*rho_h + self.k_reset*rho_l
        drho_i_dt = self.k_enter*rho_h*(V/self.V_bind)*P_infection - self.k_death*rho_i
        drho_l_dt = self.k_uptake*(I/self.I0)*rho_h - self.k_reset*rho_l
        dV_dt = self.Dv*V.laplace(self.bc) + self.k_replication*rho_i - self.k_enter*V 
        dI_dt = self.Di*I.laplace(self.bc) + self.k_release*rho_i - self.k_uptake*I
        L1 = 1 - rho_h
        
        return FieldCollection([drho_h_dt, drho_i_dt, drho_l_dt, dV_dt, dI_dt, L1])
    
    def make_pde_rhs_numba(self, state):
        laplace = state.grid.make_operator("laplace", bc=self.bc)
        
        Dv = self.Dv 
        Di = self.Di
        V_bind = self.V_bind
        I0 = self.I0
        k_reset = self.k_reset
        k_death = self.k_death
        k_replication = self.k_replication
        k_enter = self.k_enter
        k_uptake = self.k_uptake
        k_release = self.k_release
        V_inf = self.V_inf
        
        def pde_rhs(state_data, t=0):
            out = np.empty_like(state_data)
            
            rho_h = state_data[0] 
            rho_i = state_data[1]
            rho_l = state_data[2]
            V = state_data[3]
            I = state_data[4]
            
            P_infection = V/(V_inf + V) #probability of successful infection given # of infecting virions
            
            out[0] = -k_enter*rho_h*(V/V_bind)*P_infection - k_uptake*(I/I0)*rho_h + k_reset*rho_l
            
            out[1] = k_enter*rho_h*(V/V_bind)*P_infection - k_death*rho_i
            
            out[2] = k_uptake*(I/I0)*rho_h - k_reset*rho_l
            
            out[3] = Dv*laplace(V) + k_replication*rho_i - k_enter*V
            
            out[4] = Di*laplace(I) + k_release*rho_i - k_uptake*I
            
            out[5] = 1 - rho_h
            
            return out
        
        return pde_rhs

def run_simulation(params):
    plot_data = False
    
    k_uptake, k_release, k_reset = params
    
    eq = IFN_Virus_Model(k_uptake = k_uptake,
                         k_release = k_release,
                         k_reset = k_reset)
    
    #initialization
    N = 2000
    grid = PolarSymGrid(radius = [0, N], shape = N//5)
    T = 4320 #end time
    
    rho_h = ScalarField(grid, 1, label = 'Density of healthy cells')
    rho_i = ScalarField(grid, 0, label = 'Density of infected cells')
    rho_l = ScalarField(grid, 0, label = 'Density of ISG-expressing cells')
    V = ScalarField(grid, 0, label = 'Concentration of viral particles')
    I = ScalarField(grid, 0, label = 'Concentration of Interferon')
    L1 = ScalarField(grid, 0, label = 'Cost Fxn Integrand')
    
    V.data[0:2] = 3 #points 0 and 1 are initialized with nonzero virus
    init_state = FieldCollection([rho_h, rho_i, rho_l, V, I, L1])
    
    #solve PDE and store data
    storage = pde.MemoryStorage()
    sol = eq.solve(init_state, t_range = T, dt = 1e-3, tracker=["progress", storage.tracker(1)])
    
    
    #%%
    #plot kymograph
    from utilitiez import densityplot
    from matplotlib import pyplot as plt
    
    rho_h = np.array(storage.data)[:, 0, :] 
    rho_i = np.array(storage.data)[:, 1, :] 
    rho_l = np.array(storage.data)[:, 2, :]
    V = np.array(storage.data)[:, 3, :] 
    I = np.array(storage.data)[:, 4, :] 
    
    J = sol[5].integral/10**6 #Integral of cost over time and space
    
    pathname = f'uptk{k_uptake}_reset{k_reset}'
    Path(pathname).mkdir(parents=True, exist_ok=True)
    
    if plot_data == True:
        plt.figure()
        dep_variable = densityplot(rho_i, storage.times, grid.axes_coords[0])
        plt.xlabel('Time (min)')
        plt.ylabel('Space (microns)')
        plt.colorbar(dep_variable, label='Density of Infected Cells')
        plt.savefig(f'{pathname}/Infected Cell Density')
        
        plt.figure()
        dep_variable = densityplot(rho_l, storage.times, grid.axes_coords[0])
        plt.xlabel('Time (min)')
        plt.ylabel('Space (microns)')
        plt.colorbar(dep_variable, label='Density of Lockdown Cells')
        plt.savefig(f'{pathname}/Lockdown Cell Density')
    
    return {'k_uptk':k_uptake, 'k_release':k_release, 'k_reset':k_reset, 'Cost':J}


if __name__ == "__main__":
    
    pde.config["backend.numba.multithreading"] = "never"
    
    k_uptake_list = [0.1, 2.5, 5, 7.5, 10, 20, 30]
    k_release_list = [2.5, 5, 10, 20]
    k_reset_list = [0]
    
    param_grid = list(itertools.product(k_uptake_list, k_release_list, k_reset_list))
    
    with ProcessPoolExecutor() as executor:
        summary = list(executor.map(run_simulation, param_grid))
    
    #%%
    costs = np.array([data['Cost'] for data in summary])
    costs_3d = costs.reshape(len(k_uptake_list), len(k_release_list), len(k_reset_list))

    # Create 3D coordinate grids matching the itertools.product order
    U, R, S = np.meshgrid(k_uptake_list, k_release_list, k_reset_list, indexing='ij')

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot 3D points colored by Cost
    sc = ax.scatter(U, R, S, c=costs_3d, cmap='viridis', s=100, alpha=0.9, edgecolors='k')

    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label='Cost (J)')
    ax.set_xlabel('k_uptake (1/min)')
    ax.set_ylabel('k_release (1/um^3*min)')
    ax.set_zlabel('k_reset (1/min)')
    ax.set_title('Cost Landscape Across All Three Parameters')

    plt.tight_layout()
    plt.show()
    
    import pandas as pd
    
    dataframe = pd.DataFrame(summary)
    dataframe.to_excel('3d_paramsweep_data_addon_pt2.xlsx')
