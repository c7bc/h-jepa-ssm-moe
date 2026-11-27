# H-JEPA-SSM-MoE

Experimento em PyTorch que combina modelos de espaço de estados, atenção local e mistura esparsa de especialistas. O repositório inclui dois caminhos de treinamento sobre o mesmo backbone.

![Diagrama dos componentes do experimento.](docs/preview.webp)

<sub>Diagrama dos componentes do experimento.</sub>

[Ler as notas da pesquisa](PAPER.md) · [Pacote hjepa](hjepa/) · [Licença MIT](LICENSE)

## O que o repositório demonstra

| Componente | Papel | Código |
| --- | --- | --- |
| Mamba-2 | Atualiza um estado recorrente para processar sequências. | [mamba2.py](hjepa/mamba2.py) |
| Atenção local | Consulta os tokens em uma janela recente. | [layers.py](hjepa/layers.py) |
| MoE esparso | Roteia tokens para um subconjunto de especialistas. | [moe.py](hjepa/moe.py) |
| H-JEPA | Prevê representações latentes de partes da sequência. | [jepa.py](hjepa/jepa.py) |

## Reproduzir localmente

O roteiro abaixo usa PyTorch para CPU. O teste compara os componentes com implementações de referência.

~~~sh
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python tests/self_test.py
.venv/bin/python train_text.py
~~~

[train_text.py](train_text.py) usa uma obra em domínio público de Machado de Assis para treinar um modelo de caracteres. [train_synthetic.py](train_synthetic.py) demonstra o treinamento latente em sequências sintéticas. Ambos usam [hjepa/backbone.py](hjepa/backbone.py).

Os scripts de treinamento são experimentos educacionais. O tempo de execução e a qualidade de amostragem variam conforme o hardware e a configuração.
