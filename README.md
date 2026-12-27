# Forge3D Studio — Community Development Snapshot

Estúdio 3D local para geração procedural, texto para 3D, reconstrução de imagem e personagens, preview, texturas, rig e movimentos, exportação OBJ/GLB.
Snapshot do código de 26/12/2026, incluindo as mudanças do Astra 6.3. A última rodada de desenvolvimento foi interrompida; não é uma versão final certificada.

## Começar no Windows

Requisitos: Python 3.12 64-bit, Git; Node.js e Chrome opcionais para testes. Use disco com espaço para dependências e pesos. No CMD:

    git clone https://github.com/vhdepaula062-ai/Forge3D.git
    cd Forge3D
    Instalar-Forge3D.cmd
    Abrir-Forge3D.cmd

Abra http://127.0.0.1:8787. O servidor é destinado ao uso local, não à exposição na internet.

## TripoSR neural (opcional)

O código TripoSR e suas adaptações locais estão em vendor/TripoSR (MIT, upstream 107cefdc244c39106fa830359024f6a2f1c78871). O peso grande é obtido do [modelo oficial](https://huggingface.co/stabilityai/TripoSR) pelo motor. Instale PyTorch CPU/CUDA compatível conforme https://pytorch.org/get-started/locally/ na .venv312 e depois:

    .venv312\Scripts\python.exe -m pip install -r requirements-neural.txt

Caches são criados em tmp. Sem API externa de geração ou credenciais. CPU pode ser lento.

## Estrutura

- server.py: FastAPI, histórico e rotas de geração.
- character_*.py, sheet_*.py, motion_guard.py: anatomia, encaixe, rig/textura/animações.
- heightmap_engine.py, mesh_post.py, prompt_parser.py, tripo_worker.py: motores de geração.
- static/: interface e Three.js.
- vendor/: TripoSR, Anime4K, 35 movimentos CC0 em FBX/GLB e três modelos ONNX verificados.
- tests/: verificações de UI e GLB. Veja [MOVIMENTOS.md](MOVIMENTOS.md).
- motions/: coloque seus movimentos FBX/GLB licenciados.

## Contribuir

Faça fork, clone seu fork, crie branch e envie pull request para main. Descreva as mudanças e testes. Preserve versões aprovadas. Não inclua dados privados, arquivos de clientes, nem credenciais.
Ambientes virtuais, caches, banco SQLite/histórico, uploads, outputs privados, logs, rascunhos e assets sem licença de redistribuição foram preservados somente na máquina original. O código está publicado para revisão e contribuição pelo GitHub. Licença geral do projeto a definir pelo mantenedor; as dependências mantêm licenças próprias (THIRD_PARTY.md).
