# -*- coding: utf-8 -*-
"""
Created on Fri Sep 18 10:36:57 2026

@author: ricod
"""

from pde import FieldCollection, PDEBase, ScalarField, PolarSymGrid, UnitGrid
import pde
import numpy as np
from pde.visualization.movies import movie_multiple

# State layout (shared by evolution_rate, pde_rhs and the initial condition):
#   0 rho_h   healthy cells
#   1 rho_i   infected cells
#   2 rho_l   ISG-expressing ("lockdown") cells
#   3 V_ext   extracellular virus
#   4 V_int   internalized virus
#   5 I       interferon
#   6 L1      cost integrand, 1 - rho_h

class IFN_Virus_Model(PDEBase):

    def __init__(self,
                 Dv = 120, #microns^2/min
                 Di = 3000, #microns^2/min
                 V_bind = 1/3.3, #1/(PFU/um^3) #viral receptor Km, tuned
                 k_alarm = 1/30, #1/min #timescale of response
                 k_reset = 0.001, #1/min
                 k_death = 7*10**-4, #1/min
                 k_replication = 0.04, #PFU/um^3*min
                 k_enter = 0.3, #1/min; #diffusive lifetime about 2 mins
                 k_exit = 0.1, #1/min
                 k_deg_int = 1/30, #1/min; degradation of internalized virus
                 k_uptake = 2, #1/min
                 k_release = 600/500, #1/um^3*min
                 k_infect = 1/15, #1/min
                 I0 = 2.5*10**-3, #IC50 of IFN (1/um^3)
                 V_inf = 5*10**-3, #PFU/um^3; viral concentration needed to have 50% chance of infecting cell
                 bc = "neumann"):

        self.Dv = Dv
        self.Di = Di
        self.k_alarm = k_alarm
        self.k_reset = k_reset
        self.k_death = k_death
        self.k_replication = k_replication
        self.k_enter = k_enter
        self.k_exit = k_exit
        self.k_deg_int = k_deg_int
        self.k_uptake = k_uptake
        self.k_release = k_release
        self.k_infect = k_infect
        self.V_bind = V_bind
        self.V_inf = V_inf
        self.I0 = I0
        self.bc = bc

    def evolution_rate(self, state, t=0):
        # the state also carries the cost field L1 (index 6), which is not an input
        rho_h, rho_i, rho_l, V_ext, V_int, I = state.fields[:6]

        drho_h_dt = -self.k_infect*rho_h*V_int - self.k_alarm*(I/(self.I0 + I))*rho_h + self.k_reset*rho_l
        
        drho_i_dt = self.k_infect*rho_h*V_int - self.k_death*rho_i
        
        drho_l_dt = self.k_alarm*(I/(self.I0 + I))*rho_h - self.k_reset*rho_l
        
        dV_ext_dt = self.Dv*V_ext.laplace(self.bc) - self.k_enter*(V_ext/(V_ext+self.V_bind)) + self.k_exit*V_int
        
        dV_int_dt = self.k_enter*(V_ext/(V_ext+self.V_bind)) - self.k_exit*V_int - self.k_deg_int*V_int + self.k_replication*rho_i*(V_int/(self.V_inf + V_int))
        
        dI_dt = self.Di*I.laplace(self.bc) + self.k_release*rho_i - self.k_uptake*I
        
        L1 = 1 - rho_h

        return FieldCollection([drho_h_dt, drho_i_dt, drho_l_dt, dV_ext_dt, dV_int_dt, dI_dt, L1])

    def make_pde_rhs_numba(self, state):
        laplace = state.grid.make_operator("laplace", bc=self.bc)

        Dv = self.Dv
        Di = self.Di
        V_bind = self.V_bind
        k_alarm = self.k_alarm
        k_reset = self.k_reset
        k_death = self.k_death
        k_replication = self.k_replication
        k_enter = self.k_enter
        k_exit = self.k_exit
        k_deg_int = self.k_deg_int
        k_uptake = self.k_uptake
        k_release = self.k_release
        k_infect = self.k_infect
        V_inf = self.V_inf
        I0 = self.I0

        def pde_rhs(state_data, t=0):
            out = np.empty_like(state_data)

            rho_h = state_data[0]
            rho_i = state_data[1]
            rho_l = state_data[2]
            V_ext = state_data[3]
            V_int = state_data[4]
            I = state_data[5]

            out[0] = -k_infect*rho_h*V_int - k_alarm*(I/(I0 + I))*rho_h + k_reset*rho_l

            out[1] = k_infect*rho_h*V_int - k_death*rho_i

            out[2] = k_alarm*(I/(I0 + I))*rho_h - k_reset*rho_l

            out[3] = Dv*laplace(V_ext) - k_enter*(V_ext/(V_ext + V_bind)) + k_exit*V_int

            out[4] = k_enter*(V_ext/(V_ext + V_bind)) - k_exit*V_int - k_deg_int*V_int + k_replication*rho_i*(V_int/(V_inf + V_int))

            out[5] = Di*laplace(I) + k_release*rho_i - k_uptake*I

            out[6] = 1 - rho_h

            return out

        return pde_rhs

eq = IFN_Virus_Model()

#initialization
N = 2000
grid = PolarSymGrid(radius = [0, N], shape = N//5)
T = 2000 #end time
save_movie = False

rho_h = ScalarField(grid, 1, label = 'Density of healthy cells')
rho_i = ScalarField(grid, 0, label = 'Density of infected cells')
rho_l = ScalarField(grid, 0, label = 'Density of ISG-expressing cells')
V_ext = ScalarField(grid, 0, label = 'Concentration of extracellular viral particles')
V_int = ScalarField(grid, 0, label = 'Concentration of internalized viral particles')
I = ScalarField(grid, 0, label = 'Concentration of Interferon')
L1 = ScalarField(grid, 0, label = 'Cost Fxn Integrand')

V_ext.data[0:2] = 3 #points 0 and 1 are initialized with nonzero virus
init_state = FieldCollection([rho_h, rho_i, rho_l, V_ext, V_int, I, L1])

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
V_ext = np.array(storage.data)[:, 3, :]
V_int = np.array(storage.data)[:, 4, :]
I = np.array(storage.data)[:, 5, :]

J = sol[6].integral/10**6 #Integral of cost over time and space

dep_variable = densityplot(rho_l, storage.times, grid.axes_coords[0])
plt.xlabel('Time (min)')
plt.ylabel('Space (microns)')
plt.colorbar(dep_variable, label='Density of Infected Cells')

#%%
#save movie

if save_movie == True:
    if sol is not None:
        movie_quantities = [
            [{'source': 0, 'title': 'Density of Healthy Cells', 'cmap': 'viridis'}, {"source": 1, 'title': 'Density of Infected Cells', 'cmap': 'viridis'},
             {"source":2, 'title': 'Density of ISG-expressing cells', 'cmap': 'viridis'}],
            [{"source":3, 'title': 'Density of Extracellular Viral Particles', 'cmap': 'viridis'},
             {"source":4, 'title': 'Density of Internalized Viral Particles', 'cmap': 'viridis'},
             {"source":5, 'title':"Density of Interferon", 'cmap': 'viridis'}]
        ]

        movie_multiple(storage, 'viral_spread_simplified.mp4', quantities = movie_quantities)