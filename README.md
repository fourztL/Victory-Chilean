# Victory Chilean 🇨🇱

Nuestra versión de [VIctory](https://github.com/Marvisak/VIctory), la capa que
hace correr un juego de Xbox Series directamente en Windows a partir de los
archivos de tu propia copia. Esta versión está afinada para tarjetas AMD
(probada en una RX 9070 XT) y apunta a que el juego se vea **como es**, sin
quitar efectos para ganar fps, y a que no se caiga.

**Aquí no hay nada del juego**: ni archivos, ni código, ni texturas, ni
capturas. Necesitas tu propia copia. No tiene relación con el desarrollador
ni con la editorial del juego.

## Cómo va

Probado en un PC con Windows 11, **Ryzen 7 9800X3D**, **Radeon RX 9070 XT
(16 GB)** y **32 GB de RAM**. Perfil Series X, salida a 3840×2160 (el juego
dibuja a 2440×1343) y trazado de rayos encendido.

| | Antes | Ahora |
|---|---|---|
| Árboles y palmeras medio transparentes | en todas partes | sólidos |
| Vistas que llegaban vacías al shader | 700-1.000 por cuadro | 0 |
| RAM del proceso, unos minutos dentro del mundo | 36-41 GB | ~31 GB |
| Memoria compartida con la tarjeta | 17,6 GB | 13,7 GB |
| Listas de comandos vivas en el PC | ~2.000 | ~870 |
| fps en la casa del principio, con rayos | 8-16 | 13-17 |
| Menús y videos | 30 fps | 30 fps |

Lo que se ve bien: el muelle y la casa del principio de día, interiores con
luz indirecta por rayos, reflejos, agua y personajes. Los menús y las
cinemáticas cargan y se ven bien.

### Lo que todavía falla

- **La GPU se cuelga a veces** (Windows reinicia el controlador) al cabo de 1 a
  5 minutos, casi siempre cerca de la casa del principio. Siempre en las mismas
  mallas de árboles; estamos encima de ello.
- **Con 32 GB de RAM va justo.** Todavía usa unos 31 GB. Hay más ahorros
  escritos y apagados mientras los probamos (abajo).
- **Los fps los limita la CPU**, no la tarjeta: preparar cada cuadro cuesta
  50-70 ms y la GPU va al 60-85 %.
- Con rayos, a veces aparece una franja negra bajo la casa (el juego lee
  geometría que solo existe en la GPU).
- Algunas texturas llegan tarde al entrar en una zona nueva.

## Qué tiene de nuevo

- **Árboles sólidos en AMD**: las vistas crudas de los búferes que no empiezan
  en 16 bytes ahora se mueven bien, también las que se hacen para una lista.
- **Menos RAM**: un fondo común de preludios, asignadores de comandos que se
  renuevan cada 30 s, listas ociosas que se sueltan y listas ya ejecutadas que
  se reciclan al momento (`VICTORY_LAND_SPLIT=1`).
- **Menú con F1**, encima del juego: trazado de rayos, resolución de salida,
  consola, FSR 4, generación de cuadros y el panel. Lo que eliges se guarda y
  se aplica la próxima vez que lanzas.
- **Panel de rendimiento**: fps, 1 % bajo, GPU, envío, CPU, RAM, VRAM y
  resolución, todo en vivo.
- **FSR 4 y generación de cuadros de AMD** (apagados por defecto; necesitan
  las DLL firmadas del SDK de AMD).
- **Consultas de oclusión de verdad** (`VICTORY_OCCLUSION_QUERIES=1`, apagadas).
- **Diagnóstico de cuelgues**: cuando la GPU se cae, el registro dice qué
  dibujo corría, qué ranuras leía y cuándo cambiaron.
- **Grabar y reproducir un cuadro** para estudiarlo pase por pase
  ([docs/replay.md](docs/replay.md)).
- **Mando de PS5 directo**: DualSense y DualSense Edge por USB o Bluetooth,
  con vibración, sin Steam Input ni DS4Windows.
- La barra de la ventana dice **Chilenos**.

### En prueba (apagados)

| Interruptor | Qué hace |
|---|---|
| `VICTORY_LAND_SPLIT=1` | Recicla cada lista apenas la GPU la termina y retrasa solo lo que nombra. ~2 GB menos |
| `VICTORY_THIN_LAZY_EMPTY=1` | Las listas que el juego cierra vacías y nunca envía ya no se quedan con un asignador. ~0,3 GB menos |
| `VICTORY_BVH_ONE_COPY=1` | Las arenas del trazado de rayos dejan de tener la memoria dos veces. ~1,1 GB menos |

## Cómo jugar

Necesitas Windows 10/11 x64, una CPU con AVX2, una GPU con Direct3D 12,
shader model 6.6 y mesh shaders, Rust (la versión va fijada en el repo), las
herramientas de compilación de MSVC y tu propia copia del juego.

```powershell
copy victory.example.toml victory.toml      # pon tus rutas, fuera de esta carpeta
cargo build --locked --profile diag -p victory --features diagnostics
target\diag\victory.exe shaders <los archivos de shaders del juego>   # una vez, tarda unos minutos
scripts\play.ps1 -Exe <ruta del ejecutable de tu copia> -RayTracing
```

- `-RayTracing` enciende la luz indirecta por rayos del propio juego (se ve
  mucho mejor por dentro; algo más lento).
- `-Safe` deja fuera lo más nuevo; es lo primero que probar si algo se ve mal.
- `-SeriesS` usa el perfil Series S: 1080p, más rápido y más suave.
- `-Fsr4K quality|balanced|performance` activa FSR 4 a 4K. Pon en `victory.toml`
  (`[paths].fidelityfx_dir`) la carpeta con `amd_fidelityfx_upscaler_dx12.dll`
  del [SDK de AMD](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/v2.4.0/Kits/FidelityFX/signedbin).
- `-More @{VICTORY_LAND_SPLIT='1'}` pasa cualquier otro ajuste.
- `-SinMenu` no aplica lo que guardaste con F1.
- `target\diag\victory.exe warm --used` compila antes las pipelines que ya
  usaste, para que no haya tirones tras cambiar de controlador o de versión.

### Controles

- **Mando de Xbox** (o cualquiera que Windows vea como XInput): enchufar y jugar.
- **Mando de PS5** (DualSense o DualSense Edge): se lee directo por USB o
  Bluetooth, con vibración, y toma los puestos que dejan libres los mandos de
  Xbox. Si ya usas Steam Input o DS4Windows, lánzalo con
  `-More @{VICTORY_DUALSENSE='0'}` para que no aparezca dos veces.
- **Teclado y ratón** al estilo GTA V: `F2` o `` ` `` activa la cámara con el
  ratón, `Esc` o `P` la suelta.

Cada interruptor `VICTORY_...` está explicado en un comentario donde se lee.

## Créditos

Esto se construyó encima del trabajo de mucha gente. Gracias a todos:

- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)** y sus
  colaboradores: la base de todo (el cargador, los servicios del sistema, el
  back end de Direct3D 12 y el recompilador de shaders).
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**: el fork
  del que salió todo esto y las pull requests que trae; la lectura de texturas
  de vuelta con **Geckomacabre** y **cxy0072019-sketch**.
- **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**
  (beloooo): la rama para RX 9070 XT de la que partimos, la luz ambiente de
  reemplazo, los hilos de pipelines y los parches del renderer; y el trabajo de
  **romainhedouin**.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**: arreglos del trazado
  de rayos, gradientes de cubos, texturas dispersas y el puente a FidelityFX.
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)**.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)**: la guarda
  sobre todas las vistas de una página (con **Spexivus**, **joroyt** y
  **tightfall**) y las lecturas del kernel en la memoria del juego de
  **Joshua Odom**.
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)**
  y **cool_fox**: arreglos de estabilidad en AMD.
- **[trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)**:
  la comparación que nos mostró cómo bajar la RAM.
- **[notquiteog/victory-nvidia](https://github.com/notquiteog/victory-nvidia)**:
  arreglos del constructor de estructuras de rayos.
- **[crossducking/RAZDA4A-XEN](https://github.com/crossducking/RAZDA4A-XEN)**:
  la idea de mover las vistas crudas que dejaba los árboles transparentes.
- **[skornuta/victory-memory-stack](https://github.com/skornuta/victory-memory-stack)**:
  el fondo común de preludios.
- **[ivall/xcl](https://github.com/ivall/xcl)** (GPL-2.0-only): lo leímos para
  ver cómo se porta el mismo juego en otra capa; no hay código suyo aquí.
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)**:
  FSR 4 y la generación de cuadros (las DLL no van en el repo).

## Licencia

GPL-3.0-or-later, como VIctory. Ver [LICENSE](LICENSE). El único archivo que
no cubre está explicado en [docs/asset-policy.md](docs/asset-policy.md).
