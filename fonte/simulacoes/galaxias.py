import numpy as np
from ..nucleo import wilcke

class SimulacaoGalaxias:
    """
    Modelagem da Função de Massa Estelar/Galáctica usando a Distribuição Wilcke.
    
    Substitui a função de Schechter tradicional por um modelo de cauda pesada
    que admite "Monstros" (Galáxias elípticas massivas ultra-raras) de forma
    mais suave que o corte exponencial abrupto de Schechter.
    """
    
    def __init__(self, alpha_mass=1.25, massa_caracteristica=1e11, gamma_formation=0.8):
        """
        Args:
            alpha_mass: Similar ao 'slope' da função de Schechter.
            massa_caracteristica: M* (massas solares).
            gamma_formation: Parâmetro ligado à eficiência de feedback AGN.
        """
        self.alpha = alpha_mass
        self.beta = massa_caracteristica
        self.gamma = gamma_formation
        
    def simular_universo_local(self, n_galaxias=10000):
        # Gerar massas estelares
        massas = wilcke.rvs(alpha=self.alpha, gamma_param=self.gamma, size=n_galaxias)
        # Escalar por M*
        return massas * self.beta
