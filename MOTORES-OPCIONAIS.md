# Motores opcionais de imagem para 3D — candidato experimental

A branch acrescenta três escolhas independentes ao Forge3D. O modo Auto, TripoSR, imagem/volume, procedurais e animações existentes não foram alterados.
As opções aparecem desabilitadas até configuração explícita. Nenhum peso é carregado no início ou durante consulta de saúde. Ao gerar, o worker isolado verifica as dependências e memória; falhas aparecem como falhas, sem trocar de motor nem criar resultado fictício. Exportação GLB; o modelo resultante precisa de inspeção e rig/retarget separado para animações.
 
| Motor | Origem | Execução configurada |
| --- | --- | --- |
| Stable Fast 3D | [Código](https://github.com/Stability-AI/stable-fast-3d) (ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2) | CPU, opcional |
| SPAR3D | [Código](https://github.com/Stability-AI/stable-point-aware-3d) (fdc311b16809e6a8adc2f5a3407ebb3db1a95bd1) | CPU, opcional |
| TRELLIS.2 | [Código](https://github.com/microsoft/TRELLIS.2) (75fbf0183001ed9876c8dbb35de6b68552ee08bd) | Linux, CUDA e NVIDIA >= 24 GB de VRAM |

## Instalar os ambientes separados

1. Em um disco com espaço, clone cada repositório da tabela e checkout o commit citado. Não substitua vendor/TripoSR ou .venv312.
2. Crie ambiente Python separado para cada motor e siga seu README oficial. Para Windows, os dois motores Stability AI têm suporte experimental e requerem ferramentas de compilação Visual Studio 2022. Use PyTorch CPU. Para TRELLIS.2, use Linux e siga a instalação CUDA oficial em ambiente Conda isolado.
3. **Pesos SF3D e SPAR3D:** o proprietário da conta precisa ler e aceitar a licença nas páginas [SF3D](https://huggingface.co/stabilityai/stable-fast-3d) e [SPAR3D](https://huggingface.co/stabilityai/stable-point-aware-3d). Não compartilhe tokens. Depois, baixe os pesos pelo cliente Hugging Face oficial para uma pasta local, por exemplo usando o comando hf download com --local-dir. Os arquivos config.yaml e model.safetensors devem estar presentes. Leia os termos também antes de uso comercial. Nenhum peso gated é redistribuído neste projeto.
4. **TRELLIS.2:** obtenha os checkpoints de [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) e os modelos auxiliares exigidos pela configuração upstream. Não instale na GT630. O worker inicia com os caches HF em modo offline; prepare dependências e pesos antes. A primeira configuração de cada modelo deve ser feita conscientemente, sem envio de imagens a terceiros.
5. Configure as variáveis no mesmo terminal em que iniciará o Forge3D. Exemplo Windows CMD, substitua os caminhos:

    set FORGE3D_SF3D_ENABLE=1
    set FORGE3D_SF3D_PYTHON=G:\motores\sf3d-env\Scripts\python.exe
    set FORGE3D_SF3D_REPO=G:\motores\stable-fast-3d
    set FORGE3D_SF3D_MODEL=G:\motores\pesos-sf3d
    set FORGE3D_SPAR3D_ENABLE=1
    set FORGE3D_SPAR3D_PYTHON=G:\motores\spar3d-env\Scripts\python.exe
    set FORGE3D_SPAR3D_REPO=G:\motores\stable-point-aware-3d
    set FORGE3D_SPAR3D_MODEL=G:\motores\pesos-spar3d
    Abrir-Forge3D.cmd

Para TRELLIS.2 use FORGE3D_TRELLIS2_ENABLE=1 e as mesmas chaves PYTHON/REPO/MODEL no Linux. O Python aponta para o executável do ambiente CUDA; clone de TRELLIS.2 com submódulos conforme documentação. Não use uma máquina sem GPU compatível.

A checagem de memória é conservadora (8 GiB livres para SF3D/TRELLIS, 12 GiB para SPAR3D), para evitar competir com outros processos. Isso não garante que seja suficiente para qualquer imagem. Para primeira prova: PNG isolado, 512px, textura 1024, um job de cada vez.

## Testes e limitações

    python -m unittest discover -s tests -p test_optional_engines.py -v

Testes isolados cobrem opções desabilitadas, rejeição HTTP sem criar job, mock do subprocesso e validação do GLB. Eles não são prova de inferência. Nenhum resultado neural foi gerado na GT630 ou no ambiente cloud CPU. Preserve o baseline e compare o mesmo PNG, vistas frontal/lateral/traseira, materiais, contagem de faces, tempo, uso de memória, antes de promover a branch. Os motores Stability AI são sujeitos à licença própria e acesso gated; o TRELLIS.2 é MIT com dependências de licenças separadas.
