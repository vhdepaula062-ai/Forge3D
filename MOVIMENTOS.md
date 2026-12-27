# Forge3D • Personagem e movimento

Na aba **Imagem para 3D**, selecione a prancha e clique em **Gerar modelo 3D**. A imagem define a aparência e as poses. O campo **Movimento** é opcional. O comando fica no navegador e é associado ao resultado local. Ele não entra na reconstrução da malha ou das texturas.

| Pedido | Resultado |
| --- | --- |
| Campo vazio | Respirar com a espada no ombro, relaxar com ela nas costas ou bloquear na postura de combate |
| caminhar devagar uma vez | Caminhada sem repetição em 0,5× |
| golpe de espada rápido | Ataque em 1,5× |
| samba | Carrega o FBX Samba Dancing da pasta motions e adapta a dança à pose |
| saltar, correr, dançar, agachar ou conversar | Escolha uma ação por vez |

**Aplicar** ou Enter troca a ação sem gerar outra malha. O campo reconhece palavras-chave em português e inglês e o nome de cada clipe. Um comando desconhecido interrompe a animação e exibe um aviso. Use a lista para selecionar qualquer uma das 36 ações. A linha do tempo pausa ao arrastar. **Comparar** e **Pose original** restauram a postura da referência.

## Arquivos

- **Baixar .glb** guarda a pose selecionada com a biblioteca original completa e o esqueleto de 22 ossos.
- **Baixar GLB animado** grava o personagem com uma única ação, incluindo a velocidade escolhida. A repetição é uma preferência do reprodutor.
- **Importar FBX / GLB** lê do disco uma animação humanoide de até 64 MB e 3 minutos por clipe. As importações permanecem na pose aberta até mudar de pose ou recarregar a página. Salve o GLB animado antes de sair.
- A pasta **motions** ao lado de server.py é a biblioteca permanente desta máquina. O estúdio lista os arquivos FBX e GLB quando abre uma pose. Digite o nome do arquivo sem extensão ou selecione-o no grupo **Pasta de movimentos**. Só o arquivo escolhido é carregado. A amostra Samba Dancing é o [exemplo Mixamo do Three.js r160](https://github.com/mrdoob/three.js/blob/r160/examples/webgl_loader_fbx.html). Mantenha os arquivos de terceiros da pasta local fora da distribuição do código.
- Para buscar uma ação no [Mixamo](https://www.mixamo.com/), entre com a conta Adobe no site, selecione o movimento num humanoide e baixe FBX binário, de preferência sem malha, a 30 fps. Importe no Forge3D. O estúdio não envia sua prancha à Adobe nem usa credenciais. [Ajuda do Mixamo](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html).

## Alcance e inspeção

A reconstrução com esqueleto atende à disposição de vistas e marcos da prancha de espadachim fornecida. Objetos isolados continuam no fluxo TripoSR. Projetos antigos sem esqueleto precisam ser gerados novamente. As ações são adaptadas para o lugar, com amplitudes reduzidas para preservar a empunhadura. A versão de combate mantém os dois braços solidários ao tronco. A de costas mantém a espada nas costas. Para golpes, prefira **No ombro**. Movimentos amplos podem causar cruzamentos de tecido ou de membros, principalmente em poses muito diferentes da postura de origem.

O relatório por pose registra geometria, correções de UV, partes soltas em quatro projeções da malha em repouso e ajustes de altura com base nas solas. Uma silhueta conectada não garante fidelidade visual nem prova a ausência de interseções. Confira o perfil, o rosto, as costas e o movimento escolhido antes de aprovar.

## Dependências locais

O servidor usa Python com FastAPI. O processo de prancha usa Python 3.12 em .venv312 com numpy, scipy, pillow e trimesh. O pacote local [Quaternius / KinemIQ v1.0](https://github.com/Kinemiq/free-game-animations/releases/tag/v1.0) fornece 35 ações CC0 em vendor/kinemiq. O motor cria a respiração. A ampliação seletiva 2× usa os pesos [Anime4K](https://github.com/bloc97/Anime4K) CNN M, armazenados com a licença em vendor/Anime4K. A verificação de redução para a resolução original ativa Lanczos se a alteração média ultrapassar 7 níveis por canal. A contagem mapped_patches mostra quais áreas foram usadas na geração.


## Verificação reproduzível

Na raiz do projeto, com o estúdio ativo, use um resultado novo da prancha e o Chrome instalado. Substitua o identificador no exemplo se necessário. Os testes de navegador gravam prévias, relatórios e GLBs de teste na pasta do resultado.

```powershell
$env:FORGE_URL='http://127.0.0.1:8787'
$job='ID_DO_SEU_JOB'
.\.venv312\Scripts\python.exe -B test_sheet_export.py "outputs/$job"
npm ci --prefix tests
node tests/inspect.cjs "outputs/$job" model combat sling
node tests/motion-check.cjs $job
node tests/ui-check.cjs $job
```

O teste de movimento usa a amostra Samba Dancing.fbx na pasta motions. O teste geral também cria dois itens de teste no histórico, um por texto e um por preset. Em máquinas com pouca memória livre, execute os testes em sequência.

