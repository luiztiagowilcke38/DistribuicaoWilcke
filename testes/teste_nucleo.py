import unittest
import numpy as np
from scipy.integrate import quad
from fonte.nucleo import wilcke

class TestWilckeDistribution(unittest.TestCase):
    
    def test_pdf_integration(self):
        """
        Verifica se a integral da PDF sobre o suporte (0, inf) é aproximadamente 1.
        """
        alpha_values = [1.5, 2.0, 3.0]
        gamma_values = [0.5, 1.0, 1.5]
        
        for a in alpha_values:
            for g in gamma_values:
                # A função quad do scipy retorna (integral, erro)
                # wilcke.pdf(x, alpha, gamma_param)
                # O suporte é x > 0
                result, error = quad(lambda x: wilcke.pdf(x, alpha=a, gamma_param=g), 0, np.inf)
                self.assertAlmostEqual(result, 1.0, places=4, 
                                       msg=f"Falha na integral para alpha={a}, gamma={g}")

    def test_cdf_limits(self):
        """
        Verifica se CDF(0) -> 0 e CDF(inf) -> 1
        """
        self.assertAlmostEqual(wilcke.cdf(0, alpha=2, gamma_param=1), 0.0)
        self.assertAlmostEqual(wilcke.cdf(1e6, alpha=2, gamma_param=1), 1.0, places=4)

    def test_rvs_generation(self):
        """
        Verifica se a geração de números aleatórios funciona (não quebra).
        """
        rvs = wilcke.rvs(alpha=2.5, gamma_param=1.0, size=100)
        self.assertEqual(len(rvs), 100)
        self.assertTrue(np.all(rvs > 0))

if __name__ == '__main__':
    unittest.main()
