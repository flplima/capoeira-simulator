# Treino: da ginga do vídeo à rede no navegador

O corpo do app não segue quadros-chave: é um boneco sólido simulado com
massa, articulações, torque limitado, atrito e gravidade (MuJoCo), controlado
por redes neurais treinadas por reforço para gingar como um capoeirista num
vídeo de referência, sem cair, pisando no triângulo e no andamento do
berimbau. Nada é gravado: o navegador roda o próprio MuJoCo (WebAssembly) e
as redes, e o corpo decide cada movimento em tempo real. Do meio da ginga, o
corpo também solta golpes e esquivas quando pedido e volta à ginga; a perna e
o momento de entrar também vêm do treino. Os movimentos que o app oferece
hoje estão em [`src/offered.ts`](../src/offered.ts).

## Pipeline

```
vídeo de referência (duas câmeras: frente e lado)
   │  capture.py    MediaPipe Pose (rede neural) → 33 pontos 3D por quadro
   ▼
pontos 3D
   │  retarget.py   ajuste do esqueleto do boneco aos pontos (mínimos quadrados
   │                sobre as direções dos segmentos) → ângulos por quadro
   ▼
ângulos de cada câmera
   │  reference.py  fusão das câmeras (frente para o plano frontal, lado para o
   │                sagital), alinhamento de fase, simetria esquerda/direita,
   │                filtro de Fourier, pé de apoio carregando o corpo; depois,
   │                para cada andamento, o estilo (altura, inclinação, passo),
   │                IK das pernas para os pés pisarem no triângulo e IK dos
   │                braços para a guarda não atravessar a cabeça
   ▼
ciclos de referência (60, 78, 96, 114 e 130 bpm; um ciclo = um compasso de 4 tempos)
   +
golpes (kicks.py): os quadros-chave do app (o martelo, de um vídeo: video_kick.py), cada
   perna, plantados no triângulo por IK; esquivas (esquiva.py), do mesmo jeito
   +
chão (floor.py): queda de quatro e negativa — a pose de pouso e o caminho de
   volta à base — e quedas de verdade gravadas da ginga treinada (falls.py)
   │  env.py + train_mjx.py   imitação de movimento com PPO (DeepMimic), no
   │                      Modal por padrão: a política vê o andamento e dá
   │                      alvos para os motores PD; a física decide o resto
   ▼
política treinada
   │  choose.py     para cada golpe, andamento e momento do pedido, testa em
   │                simulação cada perna e cada entrada e guarda a melhor
   │  check.py      minutos seguidos trocando de toque: quedas, deriva, pés,
   │                golpes; com --recover e --push-every, quedas e levantadas
   │  export_web.py modelo + pesos da rede + referências → public/data/sim/ginga/
   ▼
navegador (src/sim/simulation.ts): MuJoCo em WebAssembly + a rede, ao vivo
```

- **Modelo (model.py).** O mesmo esqueleto do app (mesmos ossos, mesmas
  medidas, mundo com Y para cima), 70 kg divididos pelos segmentos segundo de
  Leva (1996), juntas com os mesmos ângulos anatômicos e limites, pés com sola
  plana e atrito, motores de posição com torque máximo por articulação. O
  corpo é sólido: as partes colidem entre si (menos as vizinhas de uma mesma
  articulação), então o braço não atravessa a cabeça nem as pernas se cruzam
  uma por dentro da outra.
- **Andamento e estilo.** Os toques e a ginga mudam juntos (Capoeira Angola
  é lenta, baixa e fluida, perto do chão; a Regional, no São Bento Grande, é
  rápida, de pé, cadenciada — ver as fontes no README principal). A
  referência é gerada em cinco andamentos de 60 a 130 bpm, sempre um ciclo
  completo (os dois lados) por compasso de quatro tempos: em 60 bpm o quadril
  fica ~9 cm mais baixo que no vídeo, o tronco 15 % mais inclinado e o pé que
  recua sobe como no vídeo; em 130 bpm o quadril fica ~3 cm mais alto, o
  tronco 15 % menos inclinado e o passo sobe só 55 % — passos curtos e
  rápidos. Entre dois andamentos a referência é interpolada.
- **Triângulo.** Os cantos vêm do `triangle` em
  `public/data/movements/ginga.yaml` (o mesmo que o app desenha no chão): cada
  pé descansa no seu canto da frente e vai para trás no canto de trás, apoiado
  na ponta. O `reference.py` reajusta as pernas e a raiz da referência com
  cinemática inversa para isso; tronco, braços e tempo continuam os do vídeo.
- **Equilíbrio da referência.** Uma pose copiada do vídeo não precisa ser
  possível para um corpo com massa: na primeira versão o centro de massa
  ficava ~20 cm fora do pé de apoio durante metade do ciclo (o pé que recua
  está no ar), e nenhum controle segura isso — por isso a ginga lenta caía
  mais (fica mais tempo num pé só). Agora o `reference.py` calcula o caminho
  do centro de massa pelo modelo do pêndulo invertido: o ponto de onde o chão
  empurra (ponto de momento zero, c − (h/g)·c'') tem de ficar sob o pé de
  apoio enquanto o outro está no ar, e entre os pés no resto. Num ciclo que
  se repete isso é um filtro: cada harmônico do caminho dos apoios dividido
  por 1 + (h/g)·ω² — quanto mais rápido o toque, menos o corpo balança. A IK
  coloca o centro de massa nesse caminho; o ponto de momento zero ficou a
  2–7 cm do apoio (mediana; antes 20–56 cm). Os golpes fazem o mesmo, com
  0,3 s parados na base no começo e no fim para o peso passar para o pé de
  apoio enquanto os dois pés ainda estão no chão.

- **Golpes, esquiva, cair e levantar e perna e momento.** Em [README-MOVES.md](README-MOVES.md).
- **Recompensa, treino, navegador e resultado do treino.** Em [README-TRAINING.md](README-TRAINING.md).

## Rodando

```bash
uv sync
uv run python capture.py <vídeo> 4.5 19 data/ginga.npz
uv run python retarget.py data/ginga.npz 4.84 11.2 data/ginga_fit.npz       # câmera da frente
uv run python retarget.py data/ginga.npz 11.3 18.1 data/ginga_fit_side.npz  # câmera do lado
uv run python reference.py                                                  # → data/ginga_ref.npz
# em teste, no lugar do capture.py: GVHMR na GPU do Modal, uma câmera, com o caminho do corpo no mundo
uv run modal run hmr_modal.py --video data/youtube/ZCLVQIfaPHE.mp4 --start 7.3 --end 12.2 --out data/martelo_hmr.npz --static
# vários vídeos de uma vez: cortes de cena → GVHMR em paralelo → que golpes cada trecho tem e onde começam e acabam de pé
uv run python video_shots.py --intro 6.8 data/youtube/*.mp4 > data/youtube/segments.json
uv run modal run hmr_modal.py::batch --jobs data/youtube/segments.json --out data/hmr
uv run python clip_score.py data/hmr/*.npz --json data/hmr/moves.json
uv run python clip_speed.py data/hmr/ZCLVQIfaPHE_6.8s.npz 4 13.0 41.0 data/martelo_real.npz    # o replay em câmera lenta no tempo real
uv run python retarget.py data/martelo_real.npz 13.0 19.97 data/martelo_fit_real.npz           # martelo, Capoeira Nantes
uv run python plant_clip.py data/martelo_real.npz data/martelo_fit_real.npz 13.1 15.1 data/martelo_r_ref_real.npz  # da base antes do golpe ao pouso, pés plantados, peso sobre o apoio
uv run python clip_mirror.py data/martelo_real.npz data/martelo_real_mirror.npz             # a outra perna, espelhada (o vídeo só mostra uma bem)
uv run python retarget.py data/martelo_real_mirror.npz 13.0 19.97 data/martelo_fit_real_mirror.npz
uv run python plant_clip.py data/martelo_real_mirror.npz data/martelo_fit_real_mirror.npz 13.1 15.1 data/martelo_l_ref_mirror.npz
# no Linux sem tela, o viz.py precisa de MUJOCO_GL=egl
uv run modal run --detach modal_train.py --no-wait --skill ginga --minutes 180 --out runs/ginga_tempo --init runs/ginga_tri/last.pt --log-std -2.0
uv run modal run modal_train.py::fetch --run ginga_tempo                    # traz best.pt, last.pt e log.jsonl para runs/
(cd .. && npx --yes tsx@4.19.2 scripts/sample-clips.ts martelo bencao > ml/data/clips.json)
uv run python kicks.py                                                      # → data/kicks.npz
uv run modal run --detach modal_train.py --no-wait --skill all --minutes 240 --out runs/ginga_moves --init runs/ginga_tempo/last.pt --log-std -2.0
uv run modal run modal_train.py::fetch --run ginga_moves
# sem o Modal, localmente: uv run python train_mjx.py ... (mesmas opções) ou train.py (PPO na CPU)
# o que só o train.py sabe (ginga que anda, leva empurrões e se abaixa a qualquer momento: --roams, --shoves, --ducks; golpe em qualquer momento: --window), em 32 núcleos do Modal:
uv run modal run --detach modal_cpu.py --out runs/roam_ginga --init runs/ginga_tempo/last.pt --minutes 120 --args "--skill ginga --roams 0.3 --shoves 150 --lr 5e-5"
# a ginga também treina a retomada depois de um golpe: handbacks.py grava o estado do corpo quando a rede do golpe devolve o controle, e --handbacks começa daí uma parte dos episódios
uv run python handbacks.py runs/roam_ginga/last.pt --kicks runs/ginga_moves/last.pt --esquiva runs/esquiva/last.pt   # → data/handbacks.npz
uv run modal run --detach modal_cpu.py --out runs/handback_ginga --init runs/roam_ginga/last.pt --minutes 120 --args "--skill ginga --handbacks 0.3 --roams 0.3 --shoves 150 --lr 5e-5"
# o que se mede em vídeos de rodas (ficam em data/roda): roda_video.py acha os dois jogadores, roda_stats.py mede o jogo;
# scripts/measure-jogo.ts dá os mesmos números para o jogo do app
uv run python check.py runs/ginga_moves/last.pt                              # quedas, deriva, por toque
uv run python choose.py runs/ginga_moves/last.pt                             # → data/choices.json
uv run python export_web.py runs/ginga_moves/last.pt ../public/data/sim/ginga  # → navegador
uv run python viz.py data/ginga_ref.npz ref.png                             # conferir poses
uv run python check.py runs/ginga_moves/last.pt --minutes 0.5 --record run.npz && uv run python viz.py run.npz run.png 6 7 8
                                     # o corpo treinado (em cima) e a referência que ele seguia (embaixo)
```

## Dois jogadores

O próximo passo é o jogo: dois corpos na roda, cada um vendo o outro. O
`roda.py` põe os dois frente a frente e toca os clipes de cada um, sem
física, num modelo do MuJoCo com os dois corpos: a distância entre a perna
que chuta e o corpo do outro sai das mesmas formas que a física colide. O
`sense.py` é o que um jogador percebe do outro, como uma pessoa na roda:
cabeça, mãos, quadril e pés, com a velocidade, só dentro do campo de visão
(200°), 0,2 s atrasado e com ruído, mais o andamento e a batida do berimbau.
O golpe que o outro escolheu não é informado: tem de ser lido no corpo.

```bash
uv run python clears.py              # qual esquiva livra de qual golpe, e até quando ela pode começar → data/clears.json
```

O jogador é uma rede pequena por cima das redes do corpo. O `jogo_env.py`
é o jogo em que ela aprende: a cada 0,09 s cada jogador escolhe seguir na
ginga, abaixar, esquivar para um lado ou dar um dos golpes, e para onde a
ginga anda. As regras do corpo ficam as do jogador com regras do app (só
sai da ginga descansado, para antes de chutar, e o golpe só sai se o
jogador insistir nele até começar). Além do que percebe do outro, o
jogador lembra de quem é a vez: há quanto tempo viu um pé do outro sair do
chão, ou deu o próprio golpe. Ganha quem passa um golpe perto do outro sem
tocar, se o outro esquivou (vale chutar quando o outro pode responder), e
quem esquiva de um golpe assim depois que ele começou (tem de ler o golpe,
não adivinhar); os dois perdem quando um golpe toca, e perde quem esquiva
sem golpe no ar.

Sozinho, o self-play não descobre a esquiva: aprende a chutar sem parar.
Por isso o `teach_player.py` ensina primeiro, por imitação, as regras do
jogador do app (manter a distância, rodear, esquivar para o lado do pé
que sobe, chutar na sua vez); na rodada seguinte a rede joga metade dos
jogos e as regras dizem o que fariam ali. O `train_player.py` continua
daí por self-play: a mesma rede joga dos dois lados, na CPU, sem física.

```bash
uv run python teach_player.py --rules --minutes 10                  # como as regras jogam sozinhas
uv run python teach_player.py --out runs/player_taught              # ensina as regras à rede
uv run python train_player.py --out runs/player1 --init runs/player_taught/last.pt --warm 20 --minutes 15   # self-play; log.jsonl diz como os jogos vão
uv run python train_player.py --eval runs/player1/last.pt --minutes 10
uv run python export_player.py runs/player_taught/last.pt ../public/data/sim/ginga/player.json   # a rede e as regras do corpo, para o app
(cd .. && npx --yes tsx@4.19.2 scripts/measure-jogo.ts --player public/data/sim/ginga/player.json)   # o jogo dela na física do app
```

No app, `?players=learned` na URL põe essa rede no lugar dos jogadores com regras. Os dois tipos de jogador
andam a metade da velocidade máxima da ginga: golpes e esquivas que saem de uma ginga andando mais rápido
derrubam o corpo (em 12 minutos de jogo, 22 quedas na velocidade cheia e 3 na metade).

A esquiva pelo pé que sobe chega atrasada: o golpe leva 0,3 a 0,5 s do pé levantado até o ponto mais alto, e a
esquiva leva 0,75 s para chegar embaixo. O `tell.py` ensina uma rede pequena a ler o golpe na preparação (0,6 a
0,9 s antes de o pé sair do chão), a partir do que um jogador já vê do outro, e com qual perna ele vem. Ela aprende
com jogos gravados na física do app: ensinada só com os clipes, vê golpe em toda ginga. O jogador treinado esquiva
quando ela avisa (o `tell` do arquivo do jogador). No app, `?players=early` põe esse jogador
(`player-early.json`) no lugar: em 30 jogos de um minuto, 96 % dos golpes ganham esquiva (65 % sem ela), e a
cabeça desce 0,4 s antes do ponto mais alto do golpe, não 0,4 s depois; em troca, cai e encosta um pouco mais.
Os jogadores de regras usam a mesma rede (`tell.json`) para segurar o próprio golpe quando ela lê um golpe do outro
vindo: antes, os dois às vezes chutavam juntos e as pernas se chocavam. Em 30 jogos de um minuto, as quedas caíram
de 12 para 8 e os toques de 24 para 10, com 10 golpes por minuto em vez de 11.

```bash
(cd .. && npx --yes tsx@4.19.2 scripts/record-senses.ts ml/runs/tell/senses.bin --jogos 120 --player public/data/sim/ginga/player.json)   # o que cada jogador vê, e o que o outro fazia
uv run python tell.py --senses runs/tell/senses.bin --out runs/tell                 # a rede, e com quanta antecedência ela lê o golpe
uv run python export_player.py runs/player_taught/last.pt ../public/data/sim/ginga/player-early.json runs/tell/tell.pt   # o jogador com ela
uv run python export_player.py --tell runs/tell/tell.pt ../public/data/sim/ginga/tell.json   # só ela, para os jogadores de regras
```

Para dividir o trabalho entre agentes do Claude Code, `.claude/agents/` tem o
**trainer** (treina, testa, exporta; não edita código) e o **reviewer** (julga
o movimento em imagens e no navegador; só lê), e `.agents/skills/` tem os
manuais que eles seguem (`capoeira-eval`, `capoeira-render`). A sessão
principal coordena e faz as mudanças de código. Inicie o Claude na raiz do repositório
para que eles apareçam.

O vídeo, os pontos extraídos dele, os modelos baixados e os checkpoints não
vão para o git (`.gitignore`); só o código e a simulação final exportada.
