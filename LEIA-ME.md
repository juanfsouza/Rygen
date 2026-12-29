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

- Voz nativa: inglês, espanhol, português, francês (só feminina; na masculina usa a pronúncia dela com o timbre do homem), italiano, japonês e chinês. Nos outros idiomas a voz é clonada.
- Na 1ª vez baixa também o conversor de timbre (alguns GB). Precisa de uns 6 GB de memória livre.
- Se o vídeo já estiver falado no idioma escolhido, ele não traduz: corrige o texto e refaz a fala com pronúncia nativa. Serve para tirar sotaque.
- O vídeo sai **sem lip-sync**. Para sincronizar a boca, siga depois as abas 4 e 5.
- Música de fundo some onde há fala nova.

### Escolher a voz e os áudios

- **Qual voz**: escolha uma voz e ouça a amostra. A amostra toca a voz nativa pura, sem o timbre da pessoa. Francês só tem uma voz nativa. As japonesas não têm amostra.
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
