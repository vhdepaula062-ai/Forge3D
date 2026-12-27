# Referências rotuladas (experimental)

A frente continua obrigatória. Expanda **Ângulos extras** para inserir costas, perfil direito/esquerdo e quatro vistas oblíquas. As imagens devem representar o mesmo personagem inteiro, com pose consistente, sem cortes e com fundo contrastante. Não é necessário que os arquivos tenham a mesma resolução.

- Limites: oito imagens contando a frente; tamanho máximo de 20 MB e 26 MP por imagem; 80 MB combinadas.
- Arquivos ficam locais, em `jobs/<id>/references/`, com `reference_manifest.json`. Não são transmitidos para serviços externos.
- Auto/humanoide/criatura/universal segmentam cada vista explicitamente rotulada. Se costas e um perfil forem compatíveis, a silhueta de costas valida a correspondência, perfil ajusta profundidade e frente/costas/perfil fornecem textura.
- Validação de costas: largura normalizada 0,84–1,16 da frente e IoU >= 0,76 após espelhamento/alinhamento. Perfil: largura normalizada 0,29–0,74, figura inteira, envelope contínuo de contorno. Se ambos perfis passarem, usa-se o de maior altura original; em empate, perfil direito.
- O segundo perfil e os ângulos oblíquos ainda são conservados apenas para conferência. Esta versão **não fusiona oito imagens**. Nenhum modelo neural multivista novo é ativado.
- Se uma vista não for compatível ou faltar costas/perfil, não é forçada a fusão: o motor atual usa só a frente e explica a decisão. Uma prancha única sem vistas extras conserva seu fluxo anterior.
- TripoSR, Heightmap, SF3D, SPAR3D, TRELLIS.2 e template isolado continuam sem fusão rotulada; extras são retidas localmente. Motores opcionais continuam desabilitados até configuração autorizada.
- O relatório `reference_registration` registra uploaded, checks, used_for_geometry, used_for_texture, validated_for_correspondence, retained_only e reason. Não equivale a aprovação visual.

## API

POST multipart `/api/generate/image-to-3d`, campo antigo `image` obrigatório. Arquivos opcionais:
`view_back`, `view_profile_right`, `view_profile_left`,
`view_front_threequarter_right`, `view_front_threequarter_left`,
`view_back_threequarter_right`, `view_back_threequarter_left`.
Campo desconhecido/duplicado, arquivo inválido ou limite excedido gera 400.

## Validação local
`python -m unittest discover -s tests -p 'test_*.py' -v`.
O teste usa três PNGs com máscaras de silhueta independentes, segmentação alfa real, registro, ajuste efetivo de profundidade e alinhamento real da textura de costas; também cobre upload/retention, limites e rejeição de vistas inválidas. Não demonstra fidelidade anatômica de um personagem real nem mede qualidade neural. A geração completa exige os modelos ONNX já licenciados e runtime disponíveis na instalação.

## Evidência experimental de inferência CPU (26/12/2026)

Uma referência privada com oito imagens foi processada localmente pelo motor de volume existente, com os três ONNX verificados. Apenas referências compatíveis foram registradas: frente e perfil esquerdo ajustaram geometria; costas validaram correspondência e contribuíram com textura. Demais referências permanecem guardadas.

- Tempo de inferência observado: 4,325 s (não inclui instalação/exportação/render).
- Malha: 165.826 vértices, 331.648 faces; fechada, zero bordas non-manifold.
- Landmarks: 17; IoU de registro de costas: 0,9312.
- GLB ~16 MB com rig e animações já existentes.
- 10/10 testes automatizados passaram no Windows e no cloud, incluindo registro, API e compatibilidade dos adaptadores opcionais.

A revisão visual não foi aprovada por essas métricas. Este teste demonstra execução real do motor CPU com vistas rotuladas, não reconstrução neural de oito vistas. Nenhuma imagem, peso novo ou arte privada do teste integra este commit.
