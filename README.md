# Distribuição Wilcke: Uma Abordagem Probabilística para Dinâmicas de Crescimento Complexo

**Autor:** Luiz Tiago Wilcke  
**Licença:** MIT

---

## 1. Introdução

A **Distribuição Wilcke** é um modelo probabilístico de cauda pesada projetado para descrever fenômenos onde o crescimento é governado por processos estocásticos multiplicativos com barreiras de entrada ou regimes de transição não-triviais. Ao contrário da Lei de Potência pura (Pareto/Zipf) que diverge na origem, ou da Lognormal que falha em capturar eventos extremos ("Cisnes Negros") com a devida probabilidade, a Distribuição Wilcke unifica esses comportamentos através de uma formulação baseada em Equações Diferenciais Estocásticas (SDEs) generalizadas.

Este pacote fornece uma implementação robusta em Python, compatível com o ecossistema `scipy.stats`, e módulos de simulação para quatro domínios complexos: Dinâmica Urbana, Astrofísica Galáctica, Biologia de Superorganismos e Econofísica.

---

## 2. Formulação Matemática Rigorosa

A Função de Densidade de Probabilidade (PDF) da variável aleatória $X$, denotando a magnitude do sistema (e.g., população, massa, riqueza), é dada por:

$$ f(x; \alpha, \beta, \gamma) = \frac{\gamma}{\beta \cdot \Gamma(\alpha/\gamma)} \left( \frac{x}{\beta} \right)^{-\alpha-1} \exp\left[ - \left( \frac{\beta}{x} \right)^{\gamma} \right], \quad x > 0 $$

Onde:
*   $\alpha > 0$ (**Parâmetro de Cauda**): Controla o decaimento assintótico. Para grandes valores de $x$, $f(x) \sim x^{-\alpha-1}$, recuperando a Lei de Pareto com índice $\alpha$.
*   $\beta > 0$ (**Parâmetro de Escala**): Define a escala característica do sistema.
*   $\gamma > 0$ (**Parâmetro de Estrutura**): Modula o comportamento próximo à origem e a transição para a cauda, atuando como um fator de "barreira de entrada" ou "fricção inicial".
*   $\Gamma(\cdot)$ é a função Gama de Euler.

### 2.1 Função de Distribuição Acumulada (CDF)

A probabilidade de $X$ ser menor ou igual a $x$ é expressa através da Função Gama Incompleta Regularizada Superior $Q(a, z) = \Gamma(a, z)/\Gamma(a)$:

$$ F(x) = Q\left( \frac{\alpha}{\gamma}, \left( \frac{\beta}{x} \right)^{\gamma} \right) $$

### 2.2 Momentos Estatísticos

O $n$-ésimo momento $E[X^n]$ existe se e somente se $n < \alpha$.

$$ E[X^n] = \beta^n \frac{\Gamma\left( \frac{\alpha-n}{\gamma} \right)}{\Gamma\left( \frac{\alpha}{\gamma} \right)} $$

Isso implica que para $\alpha \le 1$, a média é infinita (regime de "vencedor leva tudo" extremo). Para $1 < \alpha \le 2$, a média é finita mas a variância é infinita (flutuações violentas e não-ergodicidade).

---

## 3. Implementação Computacional

O projeto está estruturado para alta performance e extensibilidade.

### Estrutura de Diretórios
```text
DistribuicaoWilcke/
├── fonte/
│   ├── nucleo.py         # Classe WilckeGen (compatível com scipy.stats)
│   ├── utilitarios.py    # Funções Gama e otimizações numéricas
│   └── simulacoes/       # Módulos aplicados
│       ├── cidades.py
│       ├── galaxias.py
│       ├── formigueiros.py
│       └── mercado.py
├── exemplos/             # Scripts de geração de gráficos
└── testes/               # Testes unitários com unittest
```

### Exemplo de Uso (API Core)

```python
from fonte.nucleo import wilcke
import matplotlib.pyplot as plt
import numpy as np

# Instanciar a distribuição com parâmetros teóricos
# alpha=1.5 (Variância Infinita), beta=10, gamma=1.0
dados = wilcke.rvs(alpha=1.5, gamma_param=1.0, scale=10, size=10000)

# Calcular densidade teórica
x = np.linspace(0.1, 100, 1000)
pdf = wilcke.pdf(x, alpha=1.5, gamma_param=1.0, scale=10)

plt.hist(dados, bins=50, density=True, alpha=0.6, label='Simulação')
plt.plot(x, pdf, 'r-', lw=2, label='PDF Teórica Wilcke')
plt.legend()
plt.show()
```

---

## 4. Aplicações aos Sistemas Complexos

### 4.1 Dinâmica Urbana (Cidades)
Modela o crescimento das cidades sob a **Lei de Zipf Generalizada**. O módulo `cidades.py` simula sistemas onde barreiras geográficas ou burocráticas (parâmetro $\gamma$) impedem o surgimento de micro-cidades, enquanto a cauda ($\alpha \approx 1$) permite megalópoles.

![Dinâmica Urbana](exemplos/plots/cidades_zipf.png)

### 4.2 Astrofísica (Galáxias)
Substitui a Função de Schechter para descrever a distribuição de massa estelar. A Distribuição Wilcke acomoda melhor a existência de galáxias elípticas supermassivas que desafiam o corte exponencial tradicional.

![Massa Galáctica](exemplos/plots/galaxias_mass.png)

### 4.3 Biologia (Formigueiros)
Aplica-se à alometria de colônias de insetos eusociais. O crescimento da colônia é limitado pela eficiência de forrageamento ($\gamma$) e competição interespecífica, resultando em uma distribuição de biomassa robusta.

![Biomassa Formigueiros](exemplos/plots/formigueiros_bio.png)

### 4.4 Econofísica (Mercado Financeiro)
Simula retornos financeiros com **Caudas Gordas** e volatilidade estocástica. O modelo captura a maior probabilidade de eventos extremos (Crashes/Booms) comparado à distribuição Normal, essencial para gestão de risco (VaR, Expected Shortfall).

![Mercado Financeiro](exemplos/plots/mercado_volatilidade.png)

---

## 5. Instalação e Testes

Para executar o projeto, certifique-se de ter `numpy`, `scipy` e `matplotlib` instalados.

```bash
pip install numpy scipy matplotlib
```

Para rodar os testes unitários rigorosos:

```bash
python3 testes/teste_nucleo.py
```

Para regenerar as simulações e gráficos:

```bash
python3 exemplos/gerar_graficos.py
```

---
*Desenvolvido por Luiz Tiago Wilcke - 2026*
