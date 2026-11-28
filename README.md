# Esper

Um daemon local de comandos de voz para Windows, feito para ser rápido, silencioso e extensível por plugins.

A ideia aqui não é fazer mais um assistente conversacional com LLM respondendo em voz alta. O Esper funciona mais como um *Stream Deck* invisível: ele fica escutando em segundo plano (gastando quase nada de CPU e 0% de GPU quando você está quieto), entende o que você falou localmente usando Whisper e dispara uma ação no sistema levando em conta qual janela está aberta no momento.


## Como funciona por baixo dos panos

O áudio nunca toca o disco: fica em memória, passa por um filtro de voz (Silero VAD) e só vai para o `faster-whisper` quando existe fala de verdade.


Algumas escolhas práticas que vieram de testar no dia a dia:

* **Prefixo por plugin:** o prefixo padrão é `"esper"`, mas cada plugin decide se exige ele ou não (`requires_prefix`).
* **Escuta estendida:** se você falar só `"esper"` ou `"esper anota"` e fizer uma pausa pra pensar, o daemon toca um som curto de aviso e aumenta temporariamente o tempo de silêncio para você terminar a frase sem ser cortado.
* **Economia de VRAM:** se você abrir um jogo ou app pesado listado em `cpu_only_processes` (ou marcado com `preferred_device = "cpu"` em algum plugin), o Esper descarrega o modelo da GPU automaticamente e roda na CPU até o processo fechar.
* **Sons customizados:** você pode apontar seus próprios `.mp3`, `.ogg` ou `.wav` no `config.yaml` (ou deixar `null` para usar os chimes padrão).

## Rodando o projeto

### 1. Ambiente e dependências

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Se quiser rodar o `faster-whisper` na GPU NVIDIA (CUDA 12), descomente `nvidia-cublas-cu12` e `nvidia-cudnn-cu12` no `requirements.txt` antes de instalar.

### 2. Iniciar o daemon

```powershell
.\.venv\Scripts\python.exe main.py
```

### 3. Testes isolados (úteis para calibrar)

```powershell
# Ver os índices dos microfones disponíveis
.\.venv\Scripts\python.exe core\audio_listener.py --list-devices

# Testar só o VAD com barra de probabilidade ao vivo
.\.venv\Scripts\python.exe core\audio_listener.py --meter

# Testar captura + Whisper + detecção de janela sem rodar plugins
.\.venv\Scripts\python.exe -m core.transcriber
```

## Configuração (`config.yaml`)

Tudo fica no [config.yaml](config.yaml) para não precisar mexer no código:

* **`audio`:** índice do microfone (`device`), sensibilidade do VAD (`vad_threshold`), `pre_roll_ms` (pra não comer a primeira sílaba) e `silence_ms`.
* **`whisper`:** modelo (`base`, `small`, `large-v3-turbo`), `device` (`cuda`/`cpu`), `compute_type` (`float16`, `int8_float16`, `int8`), `beam_size`, lista de `cpu_only_processes` e `custom_hotwords` (siglas/nomes que o Whisper costuma errar em português, como `OBS`, `Discord`, `Docker`, `Reaper`).
* **`router`:** `min_score`, `prefix`, `prefix_aliases` (variações fonéticas aceitas), `extended_silence_ms` e `extended_timeout_s`.
* **`feedback`:** `enabled`, `volume` e caminhos para `sound_ok`, `sound_error` e `sound_listening`.

## Plugins do PoC

| Plugin | Onde atua | Exige `"esper"`? | Exemplos |
| :--- | :--- | :---: | :--- |
| `quick_notes.py` | Global | Sim | *"esper anota comprar café"*, *"esper ideia ..."*, *"esper anota isso"* (copia o texto selecionado e salva em `inbox.md`) |
| `media_control.py` | Global | Sim | *"esper pausa a música"*, *"esper próxima"*, *"esper volta música"* (envia 2× p/ voltar de fato no Spotify), *"esper recomeça"*, *"esper muta"*, *"esper aumenta/abaixa volume"* |
| `browser_control.py` | Chrome, Edge, Brave, Firefox, Opera, Zen | Não | *"nova aba"*, *"fecha aba"*, *"reabre aba"*, *"recarrega a aba"*, *"próxima aba"*, *"aba anterior"* |
| `dictation.py` | Global | Sim (pra iniciar) | *"esper digite Olá mundo"* (uma frase) ou só *"esper digite"* / *"esper transcreva"* para entrar em modo contínuo — saia com *"parar de digitar"* ou *"enviar transcrição"* (para e aperta `Enter`) |


## Como adicionar um plugin

É só jogar um arquivo `.py` dentro de `plugins/` herdando de `BasePlugin`. O roteador descobre e carrega sozinho na inicialização:

```python
from typing import Optional
from plugins.base import BasePlugin, CommandContext


class MeuPlugin(BasePlugin):
    target_processes = []          # vazio = global; ou ["reaper.exe", "obs64.exe"]
    requires_prefix = True         # False = funciona sem falar "esper"
    preferred_device = None        # "cpu" se quiser liberar a VRAM quando esse app abrir
    vocabulary_hints = ["meu comando"]

    def can_handle(self, ctx: CommandContext) -> float:
        return self.match_phrases(ctx.clean_text, ["meu comando", "executa algo"])

    def execute(self, ctx: CommandContext) -> Optional[str]:
        return "Feito!"
```

## Próximos passos

* **Rodar na bandeja do Windows (*system tray*):** funcionar em segundo plano sem precisar deixar um terminal aberto, permitindo pausar/retomar a escuta, alternar GPU/CPU e ver o status direto pelo ícone na bandeja.
* **Janela flutuante (*overlay*) para plugins:** adicionar suporte para que plugins possam exibir um overlay discreto na tela quando o comando pedir um retorno visual (por exemplo, um timer, indicador do modo de transcrição contínua ou informações rápidas sem roubar o foco da janela ativa).
