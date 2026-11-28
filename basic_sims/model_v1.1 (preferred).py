# -*- coding: utf-8 -*-
"""
Created on Fri Sep 18 10:36:57 2026

@author: ricod
"""

from pde import FieldCollection, PDEBase, ScalarField, PolarSymGrid, UnitGrid
import pde
import numpy as np
from pde.visualization.movies import movie_multiple

class IFN_Virus_Model(PDEBase):
    
    def __init__(self, 
                 Dv = 300, #microns^2/min
                 Di = 3240, #microns^2/min
                 k_infect = 0.1, #(um^3)/min
                 k_alarm = 0.05, #um^3/min
                 k_reset = 0.01, #1/min
                 k_death = 7*10**-4, #1/min
                 k_replication = 5*10**-3, #1/um^3*min
                 k_enter = 1/60, #1/min
                 k_uptake = 0.05, #1/min
                 k_release = 1, #1/(um^3*min)
                 V0 = 0.002, #PFU/um^3
                 bc = "neumann"):
        
        self.Dv = Dv
        self.Di = Di
        self.k_infect = k_infect
        self.k_alarm = k_alarm
        self.k_reset = k_reset
        self.k_death = k_death
        self.k_replication = k_replication
        self.k_enter = k_enter
        self.k_uptake = k_uptake
        self.k_release = k_release
        self.V0 = V0
        self.bc = bc
    
    def evolution_rate(self, state, t=0):
        rho_h, rho_i, rho_l, V, I = state
        
        drho_h_dt = -self.k_infect*V*(V/self.V0)/(1+(V/self.V0))*rho_h - self.k_alarm*I*rho_h + self.k_reset*rho_l
        drho_i_dt = self.k_infect*V*(V/self.V0)/(1+(V/self.V0))*rho_h - self.k_death*rho_i
        drho_l_dt = self.k_alarm*I*rho_h - self.k_reset*rho_l
        dV_dt = self.Dv*V.laplace(self.bc) + self.k_replication*rho_i - self.k_enter*V
        dI_dt = self.Di*I.laplace(self.bc) + self.k_release*rho_i - self.k_uptake*I
        
        return FieldCollection([drho_h_dt, drho_i_dt, drho_l_dt, dV_dt, dI_dt])
    
    def make_pde_rhs_numba(self, state):
        laplace = state.grid.make_operator("laplace", bc=self.bc)
        
        Dv = self.Dv 
        Di = self.Di
        k_infect = self.k_infect
        k_alarm = self.k_alarm
        k_reset = self.k_reset
        k_death = self.k_death
        k_replication = self.k_replication
        k_enter = self.k_enter
        k_uptake = self.k_uptake
        k_release = self.k_release
        V0 = self.V0
        
        def pde_rhs(state_data, t=0):
            out = np.empty_like(state_data)
            
            rho_h = state_data[0] 
            rho_i = state_data[1]
            rho_l = state_data[2]
            V = state_data[3]
            I = state_data[4]
            
            out[0] = -k_infect*(V/V0)/(1+(V/V0))*V*rho_h - k_alarm*I*rho_h + k_reset*rho_l
            
            out[1] = k_infect*V*(V/V0)/(1+(V/V0))*rho_h - k_death*rho_i
            
            out[2] = k_alarm*I*rho_h - k_reset*rho_l
            #interferon production rate scales with nonviral translation
            
            out[3] = Dv*laplace(V) + k_replication*rho_i - k_enter*V
            
            out[4] = Di*laplace(I) + k_release*rho_i - k_uptake*I
            
            return out
        
        return pde_rhs



eq = IFN_Virus_Model()

#initialization
N = 2000
grid = PolarSymGrid(radius = [0, N], shape = N//5)
T = 4320 #end time
save_movie = False

rho_h = ScalarField(grid, 1, label = 'Density of healthy cells')
rho_i = ScalarField(grid, 0, label = 'Density of infected cells')
rho_l = ScalarField(grid, 0, label = 'Density of ISG-expressing cells')
V = ScalarField(grid, 0, label = 'Concentration of viral particles')
I = ScalarField(grid, 0, label = 'Concentration of Interferon')

V.data[0] = 5 #points 0 and 1 are initialized with nonzero virus
init_state = FieldCollection([rho_h, rho_i, rho_l, V, I])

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

dep_variable = densityplot(rho_l, storage.times, grid.axes_coords[0])
plt.xlabel('Time')
plt.ylabel('Space')
plt.colorbar(dep_variable, label='Density of Lockdown Cells')

#%%
#save movie

if save_movie == True:
    if sol is not None:
        movie_quantities = [
            [{'source': 0, 'title': 'Density of Healthy Cells', 'cmap': 'viridis'}, {"source": 1, 'title': 'Density of Infected Cells', 'cmap': 'viridis'}, 
             {"source":2, 'title': 'Density of ISG-expressing cells', 'cmap': 'viridis'}],
            [{"source":3, 'title': 'Density of Viral Particles', 'cmap': 'viridis'}, 
             {"source":4, 'title':"Density of Interferon", 'cmap': 'viridis'}]
        ]
        
        movie_multiple(storage, 'viral_spread.mp4', quantities = movie_quantities) 
        
