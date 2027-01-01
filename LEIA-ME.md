# 🎙️ Rygen

Traduz vídeos para outro idioma, com voz parecida e legendas novas. Também corrige palavras ou frases que você falou errado, **com a sua própria voz**, sem regravar.

```
vídeo → transcrição (Whisper) → você edita o texto → voz nova (Voicebox, sua voz clonada)
      → lip-sync (MuseTalk no Google Colab) → vídeo final
```

Tudo é grátis. A voz e a montagem rodam no seu PC; só o lip-sync vai para o Colab, porque o MuseTalk precisa de placa NVIDIA (a RX 6600 é AMD).

---

## Instalação (uma vez só)

1. **Voicebox**: baixe e instale em https://voicebox.sh (Windows, MSI). Deixe o app aberto: na primeira geração ele baixa sozinho o modelo escolhido (Qwen3-TTS 1.7B por padrão, alguns GB).
2. **Rygen**: descompacte esta pasta onde quiser (ex.: `Documentos\Rygen`) e clique duas vezes em **`instalar.bat`**.
   Ele instala um Python isolado só para o app; não mexe em nada do seu sistema.

## Traduzir um vídeo

Abra o Voicebox, clique duas vezes em **`iniciar.bat`** e vá na aba **🌍 Traduzir vídeo**.

1. Escolha o vídeo, o idioma, o tipo de voz e marque que tem autorização.
2. Clique em **✨ Fazer tudo em 1 clique** e espere. Ele transcreve, traduz, revisa, gera a voz e monta o vídeo.

A tabela mostra o que cada frase quer dizer em português e o que a revisão mudou. O mesmo fica salvo em `relatorio_traducao.txt`, na pasta do vídeo.
Se quiser escolher as vozes antes do vídeo, siga os botões **1) Traduzir texto**, **2) Ouvir os áudios** e **3) Gerar vídeo**.

A tradução e a revisão usam o Gemma 4 E4B (Apache 2.0) pelo llama.cpp (MIT), dentro do seu PC. Na 1ª vez baixa ~5 GB.
Se essa IA não abrir, o app avisa e usa o tradutor simples (MADLAD-400), que erra mais.

| Voz | Resultado |
|---|---|
| Sotaque nativo + timbre da pessoa | Pronúncia nativa e voz parecida. Mais lenta. |
| Sotaque nativo, com outra voz | Mais rápida, mas é outra pessoa falando. |
| Clonar a voz | A mais parecida, mas **copia o sotaque** da pessoa do vídeo. |

- Voz nativa: inglês, espanhol, português, francês, italiano, japonês e chinês. Nos outros idiomas a voz é clonada.
- Na 1ª vez baixa também o conversor de timbre (alguns GB). Precisa de uns 6 GB de memória livre.
- Se o vídeo já estiver falado no idioma escolhido, ele não traduz: corrige o texto e refaz a fala com pronúncia nativa. Serve para tirar sotaque.
- O vídeo sai **sem lip-sync**. Para sincronizar a boca, siga depois as abas 4 e 5.

### Mais de uma pessoa falando

- O Rygen compara as vozes e descobre quantas pessoas falam (até 4). Cada uma ganha uma voz diferente. A **pessoa 1** é quem fala mais e usa a voz escolhida na tela.
- Em **👥 Vozes de cada pessoa** dá para ouvir cada uma e trocar a voz nova. Se uma frase ficou com a pessoa errada, mude o número na coluna **quem fala** e clique em **3) Gerar vídeo**.
- Vozes muito parecidas podem confundir. Nesse caso, diga a quantidade em **Quantas pessoas falam** e traduza de novo.

### Som de fundo e música

- A voz antiga é separada da música. Entre as falas não sobra resto da voz original, e a música do vídeo continua sem cortes.
- **Pôr uma música**: 12 músicas já vêm na pasta `musicas`. A busca mostra só músicas CC0, sem precisar de chave: os tipos da lista vêm do acervo FreePD e não têm limite; escrevendo palavras, a busca é no Openverse, que aceita umas 10 por dia. Também dá para enviar a sua. A música abaixa sozinha enquanto alguém fala.
- **🎵 Trocar só o som do vídeo pronto** muda a música em segundos, sem refazer o resto.
- CC0 é livre para uso comercial, mas alguém pode registrar por engano uma música livre no YouTube. Se aparecer aviso, conteste ou troque a música.

### Fila: vários vídeos de uma vez

- Escolha as opções, jogue os vídeos em **📋 Fila** e clique em **Pôr na fila**. Dá para pôr mais enquanto ele trabalha. Se um der erro, ele segue para o próximo.
- A fila é só da tradução. Se fechar o Rygen no meio, abra de novo e clique em **▶️ Continuar a fila**.

### Escolher a voz e os áudios

- **Qual voz**: escolha uma voz e ouça a amostra. A amostra toca a voz nativa pura, sem o timbre da pessoa. As japonesas não têm amostra.
- Quantidade: inglês 28, português 23, espanhol 19, italiano 19, chinês 8, francês 7, japonês 5. A 1ª mulher e o 1º homem de cada lista são os originais do idioma (o francês só tem a mulher). As outras são vozes de outros idiomas que passaram num teste de sotaque.
- **🎙️ Usar a voz de um áudio meu**: envie ou grave 6 a 30 segundos de uma pessoa falando, sem música. Vale para as opções **timbre** e **clonar**. Use só vozes com autorização.
- **2) Ouvir os áudios** gera as vozes sem montar o vídeo. Em **🎧 Ouvir e escolher os áudios** você ouve cada frase, gera outra versão com outra voz, escolhe a versão ou põe a sua gravação.
- **3) Gerar vídeo** usa o que você escolheu e só refaz as frases com texto ou voz diferente. Se trocar a voz do vídeo, as suas gravações ficam e as outras frases mudam.

### Legendas no novo idioma
- **Cobrir as antigas e pôr as novas**: o app lê o texto da imagem, apaga o que acompanha a fala e escreve a legenda nova no mesmo lugar, com a palavra falada em amarelo.
- **Só pôr as novas**: não mexe na imagem original. **Sem legendas**: desliga.
- Textos que não são fala (botões, rótulos, preços) continuam no idioma original.
- Um arquivo `.srt` é salvo junto do vídeo.
- Usa RapidOCR (Apache 2.0). Fontes: SIL Open Font License 1.1 (https://openfontlicense.org), exceto Permanent Marker (Apache 2.0). Todas podem ser usadas em vídeo comercial.

### Estilo das legendas
Em **🎨 Estilo das legendas**, clique em um dos 12 estilos e veja a prévia. Dá para mudar fonte, cores, tamanho, posição, maiúsculas e quantas palavras aparecem por vez. O último estilo usado fica guardado.

Para trocar o estilo de um vídeo pronto: **📂 Abrir um vídeo que já traduzi** → escolha o estilo → **💬 Refazer só as legendas do vídeo pronto**.

Quando há legenda antiga na imagem, todo estilo ganha uma caixa atrás para esconder o texto antigo. Em vídeo sem legenda, use **Só pôr as novas** para o estilo aparecer sem caixa.

## Criar UGC (foto + texto = pessoa falando)

1. Na aba **🎬 Criar UGC**, ponha a foto: nítida, da cintura para cima, com as mãos aparecendo, no formato do vídeo (vertical para Reels).
2. Escreva o texto ou cole o roteiro inteiro. Em tabela **Tempo | Cena | Fala**, só a fala é lida e a cena vira gesto. Para pedir um gesto no texto, use colchetes: `[mostra as palmas]`.
3. Escolha a voz (ou envie a sua gravação) e clique em **1) Ouvir a voz**. Confira o que ele vai falar.
4. Escolha formato, movimento e legenda e clique em **2) Criar vídeo**.

| Movimento | Resultado | Cota grátis por dia |
|---|---|---|
| Corpo e mãos (Vidu S3) | Gestos, tronco, cabelo e expressão | uns 20 s |
| Só o rosto (SoulX-FlashHead) | Só a cabeça se mexe | perto de 1 min |

- **Vidu S3:** a licença permite uso comercial, menos nos Estados Unidos, União Europeia, Reino Unido e Coreia do Sul. O vídeo sai com uma marca discreta "AI-generated" no canto, que não pode ser removida. This product is based on Vidu S3.
- **SoulX-FlashHead:** Apache 2.0.
- **A foto e a voz são enviadas para uma página pública do Hugging Face.** Use só imagem sua, de pessoa inventada ou de quem autorizou aquele vídeo e aquela fala.
- Conecte a conta grátis do Hugging Face em **🔑 Conta grátis**, com uma chave do tipo Read. Ela fica na pasta do seu usuário do Windows, não na pasta do Rygen.
- Se a cota acabar no meio, os trechos prontos ficam guardados. Volte em **📂 Continuar um UGC** no dia seguinte.
- Trocar a legenda não gasta cota. Trocar foto, formato, texto, voz ou movimento gasta.
- Detector de rosto: YuNet (MIT).

## Recriar anúncio (trocar só as partes agressivas)

1. Na aba **♻️ Recriar anúncio**, envie o vídeo e escreva **o que é verdade sobre o produto**: o que é, preço, bônus, garantia. É daí que a IA tira a força da oferta.
2. Clique em **1) Achar o que é agressivo**. Só as falas agressivas vêm marcadas. As outras ficam com a voz e a imagem originais.
3. Revise a tabela. Marque ou desmarque **troca**, edite a **fala nova** (vazia = corta) e a **cena por cima**.
4. Opcional: **Criar as cenas da tabela** (nuvem) ou envie a sua foto ou vídeo para uma fala. A cena esconde a boca, que não acompanha a fala nova.
5. **2) Ouvir as falas novas** e depois **3) Gerar vídeo**.
6. Opcional: em **Testar aberturas**, gere um vídeo por gancho.

- **Imagens (🖼️):** o Rygen olha as cenas e marca close extremo de rosto, rosto sério com rugas em destaque, anatomia, corte de pele e gosma. É o que costuma dar "Imagens e eventos negativos" no YouTube. Cubra essas falas com uma cena, mesmo quando a fala fica igual. Na 1ª vez ele baixa mais 1 GB.
- **🔎 Buscar cenas prontas** usa vídeos do [Pixabay](https://pixabay.com). Precisa de uma chave grátis, que aparece em [pixabay.com/api/docs](https://pixabay.com/api/docs/) com a conta aberta. Ela fica na pasta do seu usuário do Windows, fora do Rygen. Não use a pessoa da cena como cliente nem como quem recomenda o produto.
- **Jeito de falar:** direto, terceira pessoa, história do dia a dia ou jogo de palavras. No jogo de palavras, os dois sentidos têm que ser verdadeiros.
- **O que conta como agressivo:** resultado com prazo ou garantido, cura, ataque a médico ou tratamento, vergonha do corpo ou da idade, depoimento de resultado, segredo, escassez falsa.
- **⚠️ precisa de prova:** médico, estudo, origem do método, explicação sobre o corpo. Deixe só se for verdade e você puder mostrar.
- O Rygen não lê o texto escrito na imagem nem reconhece pessoas famosas. Confira isso e a página de venda.
- A IA pode errar para os dois lados, e nada garante aprovação do anúncio.
- As cenas usam FLUX.2 klein 4B e Wan 2.2 (Apache 2.0) em páginas públicas do Hugging Face, com a cota grátis da conta. Só a descrição da cena vai para lá, não o seu vídeo. Se a cota acabar, as prontas ficam guardadas.
- Se o vídeo tem música de fundo, ela para nas falas trocadas.

## Trocar pessoa (tirar alguém do vídeo)

1. Na aba **🙈 Trocar pessoa**, envie o vídeo e clique em **1) Achar as pessoas**. Ele mostra uma foto de cada pessoa que aparece.
2. Marque **quem tem que sair**. As cenas dela ficam com 🔴; confira e ajuste a coluna **troca**.
3. Escolha o que entra no lugar: cenas prontas do Pixabay, suas fotos ou vídeos, ou só desfocar o rosto.
4. **3) Gerar vídeo sem a pessoa**. O som continua o original.

- **⭐ Lista:** guarde alguém com um nome e ele já vem marcado nos próximos vídeos. Fica em `projetos/_pessoas`, só neste PC, e dá para apagar.
- O Rygen não sabe quem é famoso e não envia rostos para o Google. Quem marca é você.
- Desenho, esqueleto ou estátua podem aparecer na lista de pessoas: é só não marcar.
- Vai traduzir também? Troque a pessoa primeiro, no vídeo original, e traduza o resultado. A cena nova cobre também a legenda que estava embaixo.
- A troca é da cena inteira. Não é troca de rosto.
- O reconhecimento roda neste PC (YuNet e SFace, do OpenCV). Rosto muito de lado ou coberto pode passar: confira as cenas.
- Quem entra no lugar não pode ser apresentado como cliente nem como resultado do produto.

## Filtro de falha

Na aba **📺 Filtro de falha**, envie o vídeo já pronto, escolha o filtro, o começo, o fim e a área. Ao arrastar as barras aparece a imagem do instante; ao soltar, a prévia toca o trecho. **➕ Adicionar este trecho** pode ser usado quantas vezes quiser, e **🔀 Espalhar pelo vídeo** repete o trecho do começo ao fim. Depois, clique em **Gerar vídeo**. Faça por último: num vídeo com filtro, o Rygen não consegue ler bem as legendas antigas.

**🔎 Achar uma pessoa sozinho:** envie a foto e ele aplica em todas as partes em que ela aparece, seguindo o rosto. Nesse modo o rosto fica escondido, com borrão por baixo da falha. Confira o vídeo: de perfil ou coberta, a pessoa pode escapar.

É um efeito visual. Não serve para esconder da revisão de anúncios uma imagem que você não pode usar.

## Histórico

A aba **🕘 Histórico** lista todos os vídeos prontos da pasta `projetos`. Clique numa linha para assistir e baixar. Gerar de novo no mesmo projeto substitui o vídeo anterior. As abas antigas (1 a 5) ficam ocultas; para mostrar, use a opção em **⚡ Desempenho**.

## Desempenho

- No alto da tela, em **⚡ Desempenho**, escolha **Rápido** ou **Leve** (usa metade dos núcleos). A qualidade é a mesma. Nos dois, os outros programas passam na frente.
- O timbre da pessoa usa a placa de vídeo (DirectML). Na 1ª vez ele prepara isso sozinho. Se a placa não der o mesmo resultado, ou for mais lenta, ele volta ao processador. O `rygen.log` mostra "Timbre roda em: …".
- O que já foi lido de um vídeo (fala e legendas antigas) fica em `projetos/_cache`. Traduzir o mesmo vídeo para outro idioma pula essas etapas.

## Uso

Com o Voicebox aberto, clique duas vezes em **`iniciar.bat`**. O app abre no navegador.

| Aba | O que fazer |
|---|---|
| **1 · Transcrever** | Escolha o vídeo → *Transcrever*. Na 1ª vez ele baixa o Whisper (~500 MB). |
| **2 · Corrigir texto** | Edite o texto como você queria ter falado → *Encontrar mudanças*. Confira a tabela e o trecho de voz usado para clonar. |
| **3 · Gerar voz** | *Gerar todos os trechos*. Compare **Antes × Depois**; se algum não ficar bom, *Gerar de novo* (cada vez sai um pouco diferente). |
| **4 · Lip-sync (Colab)** | *Criar pacote* → rode o notebook no Colab → envie o `resultado_lipsync.zip` de volta. |
| **5 · Vídeo final** | *Montar vídeo final*. Use *Prévia rápida* para ver o resultado antes do Colab. |

Os projetos ficam em `projetos\` (um subpasta por vídeo, com tudo que foi gerado).

### Modos de cada trecho (coluna "modo")
- **lipsync**: troca a voz e redesenha a boca (precisa do Colab).
- **só áudio**: troca só a voz. Bom quando o rosto não aparece (tela, B-roll) ou está longe.
- **cortar**: remove o trecho (vira automático quando você apaga a frase inteira).

### Dicas para ficar natural
- O app regrava **a frase inteira** em volta do erro (até a pausa mais próxima), porque uma palavra solta colada costuma soar robótica.
  Para trechos mais longos, aumente a *Pausa mínima para cortar*.
- O trecho de voz para clonar deve ter **6 a 15 s de fala limpa** (sem música). Se a sua voz clonada estiver estranha, troque esse trecho.
- Deixe **Misturar o ruído ambiente** ligado: o trecho novo fica com o mesmo "ar" da sala.
- Números: escreva por extenso no texto ("noventa e sete reais") para o TTS falar certo.
- O MuseTalk trabalha a boca em 256×256. Em vídeo 4K com o rosto bem grande, a boca pode ficar um pouco mais suave que o resto.
- Não tem a voz certa? Na aba 3, use **…ou use um áudio seu**: grave a frase no microfone e o app encaixa no lugar.

## Problemas comuns
- **"Não consegui falar com o Voicebox"**: abra o app do Voicebox; o endereço padrão é `http://127.0.0.1:17493`.
- **Colab: "Sem GPU"**: *Ambiente de execução → Alterar o tipo* → **T4**.
- **Colab: trecho falhou / rosto não encontrado**: o rosto precisa aparecer de frente no trecho. Use o modo *só áudio* nesse caso.
- **Colab gratuito tem limite de uso por dia**. Se acabar, tente no dia seguinte ou use *só áudio*.

## Licenças
Rygen usa Voicebox (MIT), MuseTalk (código MIT, modelos liberados inclusive para uso comercial), faster-whisper (MIT) e FFmpeg.
Use só com a sua própria voz e vídeos seus.
- Separar voz e música: modelo UVR-MDX-NET Inst HQ 3, do Ultimate Vocal Remover (MIT, https://github.com/Anjok07/ultimatevocalremovergui).
- Reconhecer quem fala: CAM++, do 3D-Speaker (Apache 2.0).
- Músicas da pasta `musicas`: FreePD (CC0).
