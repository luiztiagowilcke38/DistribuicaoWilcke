import numpy as np
from ..nucleo import wilcke

class SimulacaoFormigueiros:
    """
    Dinâmica de Superorganismos.
    
    A distribuição modela a biomassa da colônia. O parâmetro Alpha controla a
    competição interespecífica e Gamma a eficiência metabólica da colônia
    (Lei de Kleiber generalizada estocasticamente).
    """
    
    def __init__(self, alpha_bio=1.5, biomassa_media=500, eficiencia_metabolica=1.2):
        self.alpha = alpha_bio
        self.beta = biomassa_media
        self.gamma = eficiencia_metabolica
        
    def simular_ecosistema(self, n_colonias=200):
        biomassa = wilcke.rvs(alpha=self.alpha, gamma_param=self.gamma, size=n_colonias)
        return biomassa * self.beta
