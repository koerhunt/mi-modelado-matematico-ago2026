/*
 * MINI ESTACIÓN T/H - MODELO AUTORREGRESIVO AR(p)
 * ===============================================
 * Misma base que el sketch MA(q) (muestreo, huecos, precarga, re-estimación
 * periódica, pantallas, captura y SD), ahora con el modelo del cuaderno
 * 08b_modelo_ar_p (con P_FIJO = 1 se reproduce el AR(1)):
 *
 *     X(t) = c + phi_1 X(t-1) + phi_2 X(t-2) + ... + phi_p X(t-p) + e(t)
 *
 *   1. Se toma una muestra cada INTERVALO_MIN = 5 minutos y se guardan en
 *      memoria los últimos N valores (288 = 24 h).
 *   2. SELECCIÓN DEL ORDEN p (cuaderno, "Selección del orden p"):
 *        - Se ajustan AR(1) ... AR(P_MAX) sobre LA MISMA muestra (se descartan
 *          los primeros P_MAX datos) y se calculan
 *              AIC = n ln(SSE/n) + 2k      BIC = n ln(SSE/n) + k ln(n),  k = p+1
 *          (respecto a -2 logL + 2k del sketch MA solo cambia una constante,
 *          así que el p elegido es el mismo; por Serial se imprime también el
 *          AIC gaussiano con la fórmula del MA).
 *          Los 10 SSE salen de UNA sola factorización QR de Householder de
 *          [X | y] (modelos anidados: SSE(q) = suma de z_j^2 para j > q, z = Q'y).
 *        - PACF muestral: ecuaciones de Yule-Walker de orden k (Toeplitz, LDLT)
 *          -> pacf(k) = phi_kk; bandas +-1.96/sqrt(N).
 *        - Se usa el p que minimiza el criterio elegido (CRITERIO_BIC), o un
 *          orden fijo si P_FIJO > 0.
 *   3. Estimación por mínimos cuadrados ordinarios con el p elegido
 *      (n = N - p filas, igual que el cuaderno):
 *          fila de X = [1, X(t-1), ..., X(t-p)],  y = X(t)
 *          beta = (c, phi_1..phi_p) = argmin ||X beta - y||^2
 *      resuelto con QR con pivoteo de columnas (igual que minimosCuadrados()
 *      del sketch MA), sin formar las ecuaciones normales X'X.
 *   4. Estacionariedad: raíces de  lambda^p - phi_1 lambda^(p-1) - ... - phi_p = 0
 *      = autovalores de la matriz compañera (Eigen::EigenSolver);
 *      estacionario si max|lambda| < 1.
 *      Media del proceso  mu = c / (1 - sum phi_i).
 *   5. Pronóstico recursivo a h pasos:
 *          X^(t+h) = c + sum phi_i X^(t+h-i),   X^(t+j) = X(t+j) si j <= 0
 *      con error estándar por los pesos psi del AR(p).
 *   6. Métricas de AJUSTE (residuales en la ventana, comparadas contra el
 *      modelo de persistencia X(t) ~ X(t-1)) y FUERA DE MUESTRA a 1 paso
 *      (en cada muestra se compara la lectura nueva con la predicción).
 *
 * El primer ajuste se hace al completar un ciclo de 24 h (288 muestras); después
 * el modelo (orden y coeficientes) se re-estima cada REAJUSTE_MUESTRAS muestras
 * (12 = 1 h, como el MA; con 1 se re-estima en cada muestra). La duración se
 * imprime por Serial; mientras tanto la pantalla muestra "Estimando...".
 * Al arrancar se recargan los últimos N registros de /datos_clima.csv.
 *
 * TELEMETRÍA ESP-NOW (USAR_ESPNOW): en cada muestra se envía un paquete
 * Telemetria al receptor macReceptor.
 *
 * PANTALLAS (pulsador en PIN_BOTON contra GND):
 *   Principal -> [Temperatura: modelo, diagnóstico, errores, gráfica, orden AIC, PACF]
 *             -> [Humedad:     modelo, diagnóstico, errores, gráfica, orden AIC, PACF]
 *             -> Principal
 *   - Pulsación corta : siguiente pantalla (después de la última regresa a la principal).
 *   - Pulsación larga : regresa directo a la pantalla principal.
 *   - Sin pulsar durante TIMEOUT_PANTALLA_MS: regresa a la principal.
 *
 * CAPTURA DE PANTALLA (pulsador en PIN_CAPTURA contra GND):
 *   Guarda lo que muestra la OLED en ese momento como /cap_AAAAMMDD_HHMMSS.bmp
 *   en la SD (y en formato PBM por Serial si CAPTURA_SERIAL = true).
 *   La pantalla se invierte un instante para confirmar (3 veces si falló la SD).
 *
 * El álgebra lineal usa Eigen (librería "ArduinoEigen" de hideakitai).
 */

// Eigen (álgebra lineal). Librería "ArduinoEigen" de hideakitai, se instala
// desde el Gestor de Librerías del IDE de Arduino. Se incluye primero para
// evitar choques con macros de Arduino (igual que el sketch MA).
#define EIGEN_STACK_ALLOCATION_LIMIT 0
#include <ArduinoEigenDense.h>
using Eigen::MatrixXd;
using Eigen::VectorXd;
typedef std::complex<double> Complejo;

#include <WiFi.h>
#include <esp_now.h>
#include "time.h"
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ThreeWire.h>
#include <RtcDS1302.h>
#include <Adafruit_SHT31.h>
#include <SPI.h>
#include <SD.h>
#include <math.h>
#include <string.h>

// IMPORTANTE: el IDE de Arduino escribe los prototipos de TODAS las funciones
// justo antes de la primera función del archivo. Por eso los tipos que usan
// esos prototipos (Complejo, MatrixXd, ModeloARp...) se declaran aquí arriba,
// y SET_LOOP_TASK_STACK_SIZE (que es un macro que DEFINE una función) va al
// final del archivo, nunca aquí.
struct ModeloARp;

// --- 1. DATOS WI-FI ---
const char* ssid = "TemakaMB";
const char* password = "pass1234";

const char* ntpServer = "pool.ntp.org";
const long  gmtOffset_sec = -21600; // -6 horas
const int   daylightOffset_sec = 0;

const bool ENABLE_SCREEN = true;

// --- 2. CONFIGURACIÓN PANTALLA OLED ---
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define I2C_SDA 21
#define I2C_SCL 22
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

// --- 3. CONFIGURACIÓN RELOJ DS1302 ---
ThreeWire myWire(25, 26, 27); // DAT(25), CLK(26), RST(27)
RtcDS1302<ThreeWire> Rtc(myWire);

// --- 4. CONFIGURACIÓN SENSOR SHT3X Y SD ---
Adafruit_SHT31 sht31 = Adafruit_SHT31();
#define SD_CS 5 // Pin CS de la MicroSD (SPI: SCK 18, MISO 19, MOSI 23)
bool sdOK = false;

// --- 5. ESP-NOW ---
// USAR_ESPNOW: true -> se envía un paquete por muestra (cada INTERVALO_MIN min).
// Ojo: emisor y receptor deben estar en el mismo canal Wi-Fi. Si el emisor se
// conectó al router para el NTP, queda en el canal del router.
#define USAR_ESPNOW  true

// Formato del paquete (no cambiar sin actualizar el receptor)
typedef struct {
  uint32_t contador;      // se incrementa en cada envío
  uint32_t uptime_ms;     // millis() del emisor
  float    temperatura;   // corregida
  float    humedad;       // corregida
  uint32_t heap_libre;    // ESP.getFreeHeap() del emisor
  uint8_t  estado;        // 0 = modelos AR listos, 1 = aún sin modelo, 2 = falla de la SD
} __attribute__((packed)) Telemetria;

Telemetria datosTelemetria;
uint8_t macReceptor[] = {0x70, 0x4B, 0xCA, 0x23, 0xB7, 0xBC};
esp_now_peer_info_t peerInfo;
bool espnowOK = false;

// --- 6. PULSADOR ---
// Pulsador entre PIN_BOTON y GND (se usa la resistencia pull-up interna).
// Alternativa sin cableado: usar el botón BOOT de la DevKit (GPIO 0).
#define PIN_BOTON              32
#define DEBOUNCE_MS            40
#define PULSACION_LARGA_MS     800
#define TIMEOUT_PANTALLA_MS    60000UL

// --- 6b. CAPTURA DE PANTALLA ---
// Segundo pulsador entre PIN_CAPTURA y GND (pull-up interna).
// La imagen sale del búfer de la librería (lo que se envió a la OLED), así que
// queda completa, sin los cortes que causa el refresco al tomar una foto.
//   ESCALA_CAPTURA : cada píxel de la OLED se guarda como un cuadro de N x N
//                    (1 -> 128x64, 4 -> 512x256 ~16 KB, máximo 8).
//   CAPTURA_SERIAL : además, envía la imagen por Serial en formato PBM (texto).
#define PIN_CAPTURA            33
#define ESCALA_CAPTURA         4
#define CAPTURA_SERIAL         true
// Colores del .bmp en hexadecimal 0xRRGGBB (como en HTML)
#define COLOR_CAPTURA_FONDO    0x000000      // negro
#define COLOR_CAPTURA_PIXEL    0xFFFFFF      // blanco (original); 0x33B5FF = azul

// --- 7. PARÁMETROS DEL MODELO ---
// INTERVALO_MIN : minutos entre muestras del modelo (el sensor se sigue leyendo
//                 cada 500 ms para la pantalla, pero al modelo, a la SD y a
//                 ESP-NOW solo entra una muestra cada INTERVALO_MIN minutos,
//                 alineada al reloj: hh:00, hh:05, hh:10, ...).
#define INTERVALO_MIN    5
#define MUESTRAS_DIA     (24 * 60 / INTERVALO_MIN)     // 288 muestras = 24 h
// N_VALORES     : valores en memoria por variable = ventana de ajuste (24 h).
// N_MIN_AJUSTE  : valores mínimos para el primer ajuste. Se espera un ciclo
//                 completo de 24 h (288 muestras) antes de estimar el modelo y
//                 empezar a pronosticar el siguiente ciclo.
// REAJUSTE_MUESTRAS: cada cuántas muestras se re-estima el modelo (12 = 1 h;
//                 1 = en cada muestra, ventana móvil pura).
// MAX_HUECO_MUESTRAS: huecos <= este número de muestras se rellenan con el
//                 último valor; si son mayores se aplica REINICIAR_EN_HUECO.
// GUARDAR_SD    : false -> no se escriben datos_clima.csv ni modelo_ar_p.csv
//                 (útil para pruebas; la precarga necesita que se escriban).
#define N_VALORES          MUESTRAS_DIA
#define N_MIN_AJUSTE       MUESTRAS_DIA                // 288 muestras = 24 h
#define REAJUSTE_MUESTRAS  12
#define MAX_HUECO_MUESTRAS 3                           // 15 min
#define PRECARGAR_SD       true
#define GUARDAR_SD         false
// REINICIAR_EN_HUECO: true  -> un hueco largo (o reloj hacia atrás) borra la serie.
//                     false -> se conserva la serie precargada de la SD y la
//                              muestra nueva se agrega a continuación.
#define REINICIAR_EN_HUECO false

// ORDEN DEL MODELO
// P_MAX        : orden máximo evaluado en la selección de p (cuaderno: 10).
//                La tabla de la pantalla "Orden" admite hasta 10.
// P_FIJO       : 0 -> el orden se elige automáticamente en cada ajuste.
//                1..P_MAX -> se usa siempre ese orden (1 = AR(1) del sketch anterior).
// CRITERIO_BIC : false -> se elige el p de menor AIC; true -> el de menor BIC
//                (más parsimonioso). Solo aplica si P_FIJO = 0.
#define P_MAX         5
#define P_FIJO        0
#define CRITERIO_BIC  false

static_assert(P_MAX >= 1 && P_MAX <= 10, "P_MAX debe estar entre 1 y 10");
static_assert(P_FIJO >= 0 && P_FIJO <= P_MAX, "P_FIJO debe estar entre 0 y P_MAX");
static_assert(N_MIN_AJUSTE > 3 * P_MAX, "Serie demasiado corta para evaluar P_MAX");
static_assert(N_MIN_AJUSTE <= N_VALORES, "N_MIN_AJUSTE no puede superar N_VALORES");
static_assert(REAJUSTE_MUESTRAS >= 1, "REAJUSTE_MUESTRAS debe ser >= 1");

// Gráficas (128 px de ancho = historia + pronóstico):
//   GRAF_FUT_MIN   : horizonte del pronóstico en minutos (60 = 12 pasos de 5 min).
//                    El AR(p) es recursivo: TODOS los pasos salen del modelo y la
//                    trayectoria se acerca poco a poco a la media mu.
//   GRAF_PX_PASO   : píxeles por paso del pronóstico (se "estira" para que se lea).
//   GRAF_HIST      : columnas (px) de historia = 128 - GRAF_FUT (80 con 60 min a 4 px).
//   GRAF_AGRUPAR   : mediciones que se compactan (promedian) en cada columna de
//                    la historia. Tiempo visible = GRAF_HIST * GRAF_AGRUPAR * INTERVALO_MIN:
//                      con GRAF_HIST = 80:  1 -> 6 h 40 min   2 -> 13 h 20 min   3 -> 20 h
//   GRAF_Z         : z del intervalo de predicción (0 = sin banda; 1.96 = 95 %).
//   GRAF_TOL_MEDIA : marca superior: triángulo si el pronóstico aún se distingue
//                    de mu (|X^ - mu| >= tolerancia, en C o %); punto si ya llegó.
#define GRAF_FUT_MIN    60
#define GRAF_FUT_PASOS  (GRAF_FUT_MIN / INTERVALO_MIN)           // 12 pasos
#define GRAF_PX_PASO    4
#define GRAF_FUT        (GRAF_FUT_PASOS * GRAF_PX_PASO)          // 48 px
#define GRAF_HIST       (SCREEN_WIDTH - GRAF_FUT)                // 80 px
#define GRAF_AGRUPAR    2
#define GRAF_HIST_MUESTRAS (GRAF_HIST * GRAF_AGRUPAR)             // búfer de la gráfica
#define GRAF_Z          0.0f
#define GRAF_TOL_MEDIA  0.05f
// Escala vertical AUTOMÁTICA: se ajusta a lo visible (lecturas, predicciones
// a 1 paso y pronóstico) y deja un margen arriba y abajo.
//   GRAF_MARGEN    : margen en cada lado, como fracción del rango (0.15 = 15 %).
//   GRAF_RANGO_MIN : rango mínimo de la escala (C o %), para que la variación
//                    pequeña no se exagere cuando los datos casi no cambian.
#define GRAF_MARGEN     0.15f
#define GRAF_RANGO_MIN  1.0f
// Escala fija opcional (NAN = automática). Ej.: GRAF_T_MIN 0.0f, GRAF_T_MAX 50.0f
#define GRAF_T_MIN      NAN
#define GRAF_T_MAX      NAN
#define GRAF_H_MIN      NAN
#define GRAF_H_MAX      NAN

// ============================================================
// BUFFER CIRCULAR: últimos N valores
// ============================================================
struct Serie {
  float buf[N_VALORES];
  int   head  = 0;        // siguiente posición de escritura
  int   count = 0;        // valores almacenados

  void limpiar() { head = 0; count = 0; }

  void push(float x) {
    buf[head] = x;
    head = (head + 1) % N_VALORES;
    if (count < N_VALORES) count++;
  }

  // i = 0 -> más antiguo, i = count-1 -> más reciente
  float get(int i) const { return buf[(head - count + i + 2 * N_VALORES) % N_VALORES]; }
  float ultimo()   const { return get(count - 1); }

};

// ============================================================
// MÉTRICAS ACUMULADAS: MAE, RMSE, MAPE, R2
// ============================================================
struct Metricas {
  uint32_t n = 0, nApe = 0;
  double sAbs = 0, sSq = 0, sApe = 0, sY = 0, sY2 = 0;

  void limpiar() { *this = Metricas(); }

  void agregar(float real, float pred) {
    double e = (double)real - (double)pred;           // e_t = y_t - y_hat_t
    n++;
    sAbs += fabs(e);
    sSq  += e * e;
    sY   += real;
    sY2  += (double)real * real;
    if (real != 0.0f) { sApe += fabs(e / real); nApe++; }
  }
  float mae()  const { return n ? (float)(sAbs / n) : NAN; }
  float rmse() const { return n ? (float)sqrt(sSq / n) : NAN; }
  float mape() const { return nApe ? (float)(sApe / nApe * 100.0) : NAN; }
  float r2()   const {                                  // R2 = 1 - SSE / SST
    if (n < 2) return NAN;
    double sst = sY2 - sY * sY / n;
    if (sst < 1e-9) return NAN;
    return (float)(1.0 - sSq / sst);
  }
};

// ============================================================
// ÁLGEBRA DEL AR(p)  (todo con Eigen)
// ============================================================
// Convención usada en todas las funciones:
//   x    : la serie (vector de N valores, x(0) = más antiguo)
//   beta : parámetros = (c, phi_1, ..., phi_p)  -> tamaño p + 1

// Tolerancia de dependencia lineal entre columnas (rezagos casi colineales o
// serie constante). Equivale al chequeo cond(Sxx) del cuaderno.
#define TOL_RANGO  1e-9

/*
 * matrizRezagos
 * -------------
 * Regresión del AR(k) con filas t = inicio..N-1:
 *       fila r de X = [1, x(t-1), ..., x(t-k)]     y(r) = x(t),   t = inicio + r
 */
void matrizRezagos(const VectorXd& x, int k, int inicio, MatrixXd& X, VectorXd& y) {
  const int n = x.size() - inicio;
  X.resize(n, k + 1);
  X.col(0).setOnes();
  for (int i = 1; i <= k; i++) X.col(i) = x.segment(inicio - i, n);   // x(t-i)
  y = x.tail(n);
}

/*
 * minimosCuadrados  (igual que el sketch MA)
 * ----------------
 * beta que minimiza || X * beta - y ||^2, resuelto con QR (pivoteo de
 * columnas), que es numéricamente más estable que las ecuaciones normales.
 * Devuelve false si las columnas de X son linealmente dependientes.
 */
bool minimosCuadrados(const MatrixXd& X, const VectorXd& y, VectorXd& beta) {
  Eigen::ColPivHouseholderQR<MatrixXd> qr(X);
  qr.setThreshold(TOL_RANGO);
  if (qr.rank() < X.cols()) return false;
  beta = qr.solve(y);
  return true;
}

/*
 * sseAnidadosQR  (selección del orden con UNA sola factorización)
 * -------------
 * Arma la matriz aumentada A = [X | y] con filas t = K..N-1,
 *       X = [1, x(t-1), ..., x(t-K)],   y = x(t)
 * y la factoriza con QR de Householder (sin pivoteo, para respetar el orden
 * de las columnas) IN SITU, sobre la misma A, para no duplicar ~27 KB de heap:
 *
 *       A = Q R,     z = última columna de R  (= Q' y)
 *
 * Como Q es ortogonal y los modelos están anidados (el AR(q) usa las primeras
 * q+1 columnas de X), el SSE de CADA orden sale de la misma R:
 *
 *       SSE(q) = sum_{j = q+1 .. K+1} z_j^2
 *
 * sse(q) = NAN si alguna columna 1..q es (casi) dependiente de las anteriores.
 * n = número de filas (común a todos los órdenes).
 */
void sseAnidadosQR(const VectorXd& x, int K, VectorXd& sse, int& n) {
  n = x.size() - K;
  MatrixXd A(n, K + 2);
  A.col(0).setOnes();
  for (int i = 1; i <= K; i++) A.col(i) = x.segment(K - i, n);   // x(t-i)
  A.col(K + 1) = x.tail(n);                                      // y = x(t)
  const VectorXd normas = A.colwise().norm().transpose();

  Eigen::HouseholderQR<Eigen::Ref<MatrixXd>> qr(A);     // R queda en el triángulo superior de A
  const VectorXd z = A.col(K + 1).head(K + 2);

  sse = VectorXd::Constant(K + 1, NAN);                 // índice = q
  for (int q = 0; q <= K; q++) {
    if (fabs(A(q, q)) <= TOL_RANGO * normas(q)) break;  // columna dependiente
    sse(q) = z.segment(q + 1, K + 1 - q).squaredNorm();
  }
}

/*
 * pacfYuleWalker
 * --------------
 * ACF muestral (dividida entre N, igual que el cuaderno) y PACF: para cada
 * orden k se resuelven las ecuaciones de Yule-Walker  R_k phi = r(1..k)
 * (R_k = matriz de Toeplitz de autocorrelaciones, LDLT) y pacf(k) = phi_k.
 * Da lo mismo que Durbin-Levinson (statsmodels: pacf(method="ldb")).
 * pacf(0) = 1; NAN donde no se pudo calcular.
 */
void pacfYuleWalker(const VectorXd& x, int K, VectorXd& pacf) {
  const int N = x.size();
  pacf = VectorXd::Constant(K + 1, NAN);
  const VectorXd xc = x.array() - x.mean();
  VectorXd r(K + 1);
  for (int k = 0; k <= K; k++) r(k) = xc.head(N - k).dot(xc.tail(N - k)) / N;
  if (r(0) <= 1e-12) return;                            // serie constante
  r /= r(0);

  pacf(0) = 1.0;
  for (int k = 1; k <= K; k++) {
    MatrixXd Rk(k, k);
    for (int i = 0; i < k; i++)
      for (int j = 0; j < k; j++) Rk(i, j) = r(std::abs(i - j));
    Eigen::LDLT<MatrixXd> ldlt(Rk);
    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) break;
    pacf(k) = ldlt.solve(r.segment(1, k))(k - 1);
  }
}

/*
 * raicesCaracteristicas
 * ---------------------
 * Raíces de lambda^p - phi_1 lambda^(p-1) - ... - phi_p = 0 como autovalores
 * de la matriz compañera (igual que esInvertible() del sketch MA):
 *
 *          | phi_1 phi_2 ... phi_p |
 *     C =  |   1     0   ...   0   |
 *          |   0     1   ...   0   |
 *
 * Devuelve false si el cálculo de autovalores falla.
 */
bool raicesCaracteristicas(const double* phi, int p, Complejo* z) {
  MatrixXd C = MatrixXd::Zero(p, p);
  for (int j = 0; j < p; j++) C(0, j) = phi[j];
  for (int i = 1; i < p; i++) C(i, i - 1) = 1.0;
  Eigen::EigenSolver<MatrixXd> es(C, false);            // false: solo autovalores
  if (es.info() != Eigen::Success) return false;
  for (int i = 0; i < p; i++) z[i] = es.eigenvalues()(i);
  return true;
}

// Copia la ventana (buffer circular) a un vector de Eigen, en orden cronológico
VectorXd serieAVector(const Serie& s) {
  VectorXd x(s.count);
  for (int i = 0; i < s.count; i++) x(i) = s.get(i);
  return x;
}
// ============================================================
// MODELO AR(p) DE UNA VARIABLE (temperatura o humedad)
// ============================================================
struct ModeloARp {
  const char* nombre;
  const char* letra;     // "T" / "H"
  const char* unidad;
  float lo, hi;          // límites físicos del pronóstico
  float escMin, escMax;  // escala fija de la gráfica (NAN = automática)

  Serie serie;

  // --- Selección del orden (AR(1)..AR(P_MAX) sobre la misma muestra) ---
  bool   selOk = false;
  int    nSel = 0;                  // filas comunes = N - P_MAX
  double aic[P_MAX + 1], bic[P_MAX + 1], rmseSel[P_MAX + 1];   // índice = p
  int    pAic = 0, pBic = 0;
  double pacf[P_MAX + 1];           // PACF muestral, pacf[0] = 1
  float  banda = NAN;               // 1.96 / sqrt(N)
  int    pPacf = 0;                 // último retardo significativo (<= P_MAX)

  // --- Modelo estimado con el orden elegido (cuaderno, pasos 1 a 11) ---
  bool   ok = false;
  int    p = 0;                     // orden en uso
  int    nAjuste = 0;               // N de la ventana usada en el último ajuste
  int    nFilas = 0;                // n = N - p
  double xMedia[P_MAX], yMedia = 0;
  double phi[P_MAX] = {0}, c = NAN;
  double sigma2 = NAN;              // SSE / (n - p - 1)
  double sumaPhi = NAN, radioMax = NAN;
  Complejo raices[P_MAX];
  double rmsePers = NAN;            // RMSE del modelo de persistencia X(t) ~ X(t-1)
  Metricas ajuste;                  // residuales dentro de la ventana (in-sample)

  // --- Evaluación fuera de muestra a 1 paso ---
  float    predSig  = NAN;   // pronóstico para la próxima muestra
  float    predEval = NAN;   // pronóstico que se evaluó en la última muestra
  int      pEval    = 0;     // orden del modelo que hizo predEval
  Metricas unPaso;

  // --- Historia para la gráfica (GRAF_AGRUPAR mediciones por columna) ---
  float histReal[GRAF_HIST_MUESTRAS];
  float histPred[GRAF_HIST_MUESTRAS];
  int   histHead = 0, histCount = 0;

  ModeloARp(const char* n, const char* l, const char* u, float lo_, float hi_,
            float escMin_ = NAN, float escMax_ = NAN)
    : nombre(n), letra(l), unidad(u), lo(lo_), hi(hi_), escMin(escMin_), escMax(escMax_) {
    for (int i = 0; i <= P_MAX; i++) aic[i] = bic[i] = rmseSel[i] = pacf[i] = NAN;
    for (int i = 0; i < P_MAX; i++) xMedia[i] = NAN;
  }

  float media() const {                       // mu = c / (1 - sum phi)
    if (!estacionario() || fabs(1.0 - sumaPhi) < 1e-12) return NAN;
    return (float)(c / (1.0 - sumaPhi));
  }
  bool estacionario() const { return ok && radioMax < 1.0; }
  float mejoraPers() const {                  // % de mejora del RMSE vs persistencia
    if (!ok || !(rmsePers > 0)) return NAN;
    return (float)(100.0 * (1.0 - ajuste.rmse() / rmsePers));
  }

  // ---------- Selección de p: AIC, BIC y PACF ----------
  // AR(1)..AR(P_MAX) sobre las MISMAS filas t = P_MAX..N-1 (una sola QR).
  void seleccionar(const VectorXd& x) {
    const int N = x.size();
    selOk = false;
    pAic = pBic = pPacf = 0;
    for (int q = 0; q <= P_MAX; q++) aic[q] = bic[q] = rmseSel[q] = pacf[q] = NAN;

    VectorXd sse;
    sseAnidadosQR(x, P_MAX, sse, nSel);

    double mejorA = INFINITY, mejorB = INFINITY;
    for (int q = 1; q <= P_MAX; q++) {
      if (isnan(sse(q))) break;                         // rezago q dependiente
      const double s  = fmax(sse(q), 1e-12);
      const double ll = nSel * log(s / nSel);
      aic[q] = ll + 2.0 * (q + 1);
      bic[q] = ll + (q + 1) * log((double)nSel);
      rmseSel[q] = sqrt(s / nSel);
      if (aic[q] < mejorA) { mejorA = aic[q]; pAic = q; }
      if (bic[q] < mejorB) { mejorB = bic[q]; pBic = q; }
    }
    selOk = (pAic > 0);

    // PACF (Yule-Walker con LDLT) y último retardo fuera de las bandas
    VectorXd pc;
    pacfYuleWalker(x, P_MAX, pc);
    banda = 1.96f / sqrtf((float)N);
    for (int k = 0; k <= P_MAX; k++) {
      pacf[k] = pc(k);
      if (k > 0 && !isnan(pc(k)) && fabs(pc(k)) > banda) pPacf = k;
    }
  }

  // ---------- Ajuste: selección de p + MCO sobre la ventana ----------
  // Devuelve false si no se pudo estimar; en ese caso se conserva el modelo
  // anterior (si lo había), igual que el sketch MA.
  bool ajustar() {
    const int N = serie.count;
    if (N < N_MIN_AJUSTE) return false;

    const VectorXd x = serieAVector(serie);

    seleccionar(x);
    const int pp = (P_FIJO > 0) ? P_FIJO : (CRITERIO_BIC ? pBic : pAic);
    if (pp < 1) {
      Serial.printf("[%s] sin orden valido (rezagos colineales): se conserva el modelo anterior\n", nombre);
      return false;
    }

    // MCO con el p elegido: n = N - p filas (cuaderno). El resultado se guarda
    // en el modelo solo si la estimación tiene éxito.
    MatrixXd X;
    VectorXd y, beta;
    matrizRezagos(x, pp, pp, X, y);
    if (!minimosCuadrados(X, y, beta)) {
      Serial.printf("[%s] X de rango incompleto con p=%d: se conserva el modelo anterior\n", nombre, pp);
      return false;
    }
    const VectorXd res = y - X * beta;                  // residuales e(t)

    p       = pp;
    nFilas  = X.rows();
    nAjuste = N;
    c       = beta(0);
    yMedia  = y.mean();
    for (int i = 0; i < P_MAX; i++) {
      phi[i]    = (i < p) ? beta(i + 1) : 0.0;
      xMedia[i] = (i < p) ? X.col(i + 1).mean() : NAN;
    }
    sumaPhi = beta.tail(p).sum();

    // Métricas de ajuste (pred = y - e) y modelo de persistencia X(t) ~ X(t-1)
    ajuste.limpiar();
    for (int r = 0; r < nFilas; r++) ajuste.agregar(y(r), y(r) - res(r));
    sigma2   = (nFilas > p + 1) ? res.squaredNorm() / (nFilas - p - 1) : NAN;
    rmsePers = sqrt((y - X.col(1)).squaredNorm() / nFilas);

    // Estacionariedad: raíces = autovalores de la matriz compañera
    radioMax = NAN;
    if (raicesCaracteristicas(phi, p, raices)) {
      radioMax = 0;
      for (int i = 0; i < p; i++) radioMax = fmax(radioMax, std::abs(raices[i]));
    }

    ok = true;
    predSig = pronostico1();                  // pronóstico con los nuevos parámetros
    return true;
  }

  // AIC gaussiano con la fórmula del sketch MA (-2 logL + 2k, k = p + 2),
  // sobre las nFilas residuales del ajuste. Solo para comparar entre modelos.
  double aicGauss() const {
    if (!ok || !(ajuste.sSq > 0) || nFilas <= 0) return NAN;
    const double s2 = ajuste.sSq / nFilas;
    return nFilas * (log(2.0 * M_PI * s2) + 1.0) + 2.0 * (p + 2);
  }

  // Pronóstico recursivo: out[h-1] = X^(t+h), h = 1..H
  void trayectoria(float* out, int H) const {
    if (!ok || serie.count < p) { for (int h = 0; h < H; h++) out[h] = NAN; return; }
    const Eigen::Map<const VectorXd> ph(phi, p);      // (phi_1 .. phi_p), sin copiar
    double w[P_MAX];                                  // w[i] = X(t-i)
    for (int i = 0; i < p; i++) w[i] = serie.get(serie.count - 1 - i);
    for (int h = 0; h < H; h++) {
      const double x = c + ph.dot(Eigen::Map<const VectorXd>(w, p));
      for (int i = p - 1; i > 0; i--) w[i] = w[i - 1];
      w[0] = x;                                       // se recursa con el valor sin recortar
      float f = (float)x;
      if (f < lo) f = lo;
      if (f > hi) f = hi;
      out[h] = f;
    }
  }

  float pronostico1() const { float f; trayectoria(&f, 1); return f; }

  // Error estándar del pronóstico a h pasos con los pesos psi del AR(p):
  //   psi_0 = 1,  psi_j = sum_{i=1..min(j,p)} phi_i psi_{j-i}
  //   Var[e(t+h|t)] = sigma2 * (psi_0^2 + ... + psi_{h-1}^2)
  // se[h-1] = error a h pasos, h = 1..H (H <= GRAF_FUT_PASOS)
  void errorTrayectoria(float* se, int H) const {
    double psi[GRAF_FUT_PASOS], v = 0;
    for (int j = 0; j < H; j++) {
      // psi_j = (phi_1..phi_m) . (psi_{j-1}..psi_{j-m}),  m = min(j, p)
      const int m = (j < p) ? j : p;
      const double s = (j == 0) ? 1.0
        : Eigen::Map<const VectorXd>(phi, m).dot(Eigen::Map<const VectorXd>(psi + j - m, m).reverse());
      psi[j] = s;
      v += s * s;
      se[j] = (ok && !isnan(sigma2)) ? (float)sqrt(sigma2 * v) : NAN;
    }
  }

  float histRealAt(int i) const { return histReal[(histHead - histCount + i + 2 * GRAF_HIST_MUESTRAS) % GRAF_HIST_MUESTRAS]; }
  float histPredAt(int i) const { return histPred[(histHead - histCount + i + 2 * GRAF_HIST_MUESTRAS) % GRAF_HIST_MUESTRAS]; }

  // Registra una lectura real. Si evaluar = true se acumula el error de la
  // predicción hecha para esta muestra. El modelo NO se re-estima aquí
  // (eso lo hace ajustarModelos() cada REAJUSTE_MUESTRAS muestras).
  void actualizar(float x, bool evaluar) {
    predEval = evaluar ? predSig : NAN;
    pEval    = isnan(predEval) ? 0 : p;
    if (!isnan(predEval)) unPaso.agregar(x, predEval);

    histReal[histHead] = x;
    histPred[histHead] = predEval;
    histHead = (histHead + 1) % GRAF_HIST_MUESTRAS;
    if (histCount < GRAF_HIST_MUESTRAS) histCount++;

    serie.push(x);
    predSig = pronostico1();                  // con los parámetros vigentes
  }

  // Hueco largo con REINICIAR_EN_HUECO: se borra la serie pero se conservan
  // los parámetros (igual que el MA); se vuelve a pronosticar en cuanto haya
  // p valores y se re-estima al completar otra vez N_MIN_AJUSTE.
  void reiniciar() {
    serie.limpiar();
    histHead = histCount = 0;
    predSig = predEval = NAN;
  }
};

ModeloARp arT("Temperatura", "T", "C", -INFINITY, INFINITY, GRAF_T_MIN, GRAF_T_MAX);
ModeloARp arH("Humedad", "H", "%", 0.0f, 100.0f, GRAF_H_MIN, GRAF_H_MAX);

uint32_t ultimaMuestraAbs = 0;   // nº de intervalo (desde 2000-01-01) de la última muestra
bool     hayMuestra = false;
int      muestrasDesdeAjuste = 0;
unsigned long duracionAjusteMs = 0;

int minutosReajuste() {
  int faltan = REAJUSTE_MUESTRAS - muestrasDesdeAjuste;
  return (faltan > 0 ? faltan : 0) * INTERVALO_MIN;
}

/*
 * registrarMuestra
 * ----------------
 * Agrega una muestra (una por intervalo de INTERVALO_MIN minutos) a ambas
 * variables manejando los huecos. Devuelve true si se procesó (intervalo nuevo).
 */
bool registrarMuestra(uint32_t muestraAbs, float t, float h) {
  bool evaluar = true;
  if (hayMuestra) {
    int64_t salto = (int64_t)muestraAbs - (int64_t)ultimaMuestraAbs;
    if (salto == 0) return false;                       // mismo intervalo
    if (salto < 0 || salto > MAX_HUECO_MUESTRAS) {      // reloj hacia atrás o hueco largo
      // La predicción pendiente se hizo antes del hueco: no se evalúa.
      evaluar = false;
      if (REINICIAR_EN_HUECO) {
        Serial.printf("-> Hueco de %ld min: se reinicia la serie\n", (long)(salto * INTERVALO_MIN));
        arT.reiniciar();
        arH.reiniciar();
      } else {
        Serial.printf("-> Hueco de %ld min: se conserva la serie\n", (long)(salto * INTERVALO_MIN));
      }
    } else {
      // Huecos cortos: se repite el último valor (sin evaluar errores)
      for (int64_t i = 1; i < salto; i++) {
        arT.actualizar(arT.serie.ultimo(), false);
        arH.actualizar(arH.serie.ultimo(), false);
        muestrasDesdeAjuste++;
      }
    }
  }
  arT.actualizar(t, evaluar);
  arH.actualizar(h, evaluar);
  muestrasDesdeAjuste++;
  ultimaMuestraAbs = muestraAbs;
  hayMuestra = true;
  return true;
}

bool necesitaAjuste() {
  if (arT.serie.count < N_MIN_AJUSTE) return false;
  return !arT.ok || !arH.ok || muestrasDesdeAjuste >= REAJUSTE_MUESTRAS;
}

void ajustarModelos() {
  if (ENABLE_SCREEN) {
    display.fillRect(0, 54, SCREEN_WIDTH, 10, SSD1306_BLACK);
    display.setTextSize(1);
    display.setCursor(0, 54);
    display.print("Estimando AR(p)...");
    display.display();
  }
  unsigned long t0 = millis();
  arT.ajustar();
  arH.ajustar();
  duracionAjusteMs = millis() - t0;
  muestrasDesdeAjuste = 0;
  Serial.printf("-> AR re-estimado en %lu ms: T AR(%d), H AR(%d)\n",
                duracionAjusteMs, arT.p, arH.p);
}

/*
 * precargarDesdeSD
 * ----------------
 * Lee el final de /datos_clima.csv y vuelve a pasar los últimos ~N registros
 * por registrarMuestra() (sin estimar: el ajuste se hace una sola vez al
 * terminar). Acepta los dos formatos usados por los sketches:
 *   Fecha,Hora,T,H                                     (sketch base)
 *   Fecha,Hora,T_orig,H_orig,T_corr,H_corr[,pred...]   (sketches GM / MA / este)
 */
void precargarDesdeSD() {
  File f = SD.open("/datos_clima.csv", FILE_READ);
  if (!f) return;

  const size_t BYTES_POR_LINEA = 80;   // estimación holgada
  size_t tam = f.size();
  // Se leen hasta N*INTERVALO_MIN renglones por si el archivo tiene registros
  // de cada minuto (sketches anteriores): solo entra el primero de cada intervalo.
  size_t bytesNecesarios = (size_t)(N_VALORES * INTERVALO_MIN + 10) * BYTES_POR_LINEA;
  if (tam > bytesNecesarios) {
    f.seek(tam - bytesNecesarios);
    f.readStringUntil('\n');           // descarta la línea parcial
  }

  char linea[128];
  uint32_t leidas = 0;
  while (f.available()) {
    size_t len = f.readBytesUntil('\n', linea, sizeof(linea) - 1);
    linea[len] = '\0';
    int d, mo, y, hh, mi, ss;
    float a, b, c, e;
    int r = sscanf(linea, "%d/%d/%d,%d:%d:%d,%f,%f,%f,%f", &d, &mo, &y, &hh, &mi, &ss, &a, &b, &c, &e);
    float t, h;
    if (r >= 10)     { t = c; h = e; }   // columnas corregidas
    else if (r == 8) { t = a; h = b; }
    else continue;                       // encabezado o línea inválida
    if (isnan(t) || isnan(h)) continue;

    RtcDateTime fecha(y, mo, d, hh, mi, ss);
    if (registrarMuestra(fecha.TotalSeconds() / (60UL * INTERVALO_MIN), t, h)) leidas++;
  }
  f.close();
  Serial.printf("-> Precarga SD: %lu registros, en memoria %d/%d\n",
                (unsigned long)leidas, arT.serie.count, N_VALORES);
}

// ============================================================
// PANTALLAS
// ============================================================
// 0 = principal; 1..6 = temperatura; 7..12 = humedad
#define SUBPANTALLAS   6       // modelo, diagnóstico, errores, gráfica, orden, PACF
#define NUM_PANTALLAS  (1 + 2 * SUBPANTALLAS)

int pantalla = 0;
bool redibujar = true;
unsigned long ultimoBotonMs = 0;

// Minutos que faltan para completar N_MIN_AJUSTE muestras, como "23h55m"
void fmtFaltan(char* out, size_t len, int muestrasEnMemoria) {
  int minutos = (N_MIN_AJUSTE - muestrasEnMemoria) * INTERVALO_MIN;
  if (minutos < 0) minutos = 0;
  snprintf(out, len, "%dh%02dm", minutos / 60, minutos % 60);
}

void fmt(char* out, size_t len, float v, int dec) {
  if (isnan(v) || isinf(v)) snprintf(out, len, "--");
  else snprintf(out, len, "%.*f", dec, v);
}

void filaTabla(const char* etiqueta, float a, float b, int dec) {
  char sa[12], sb[12];
  fmt(sa, sizeof(sa), a, dec);
  fmt(sb, sizeof(sb), b, dec);
  display.printf("%-5s%8s%8s\n", etiqueta, sa, sb);
}

const char* nombreCriterio() {
  if (P_FIJO > 0) return "fijo";
  return CRITERIO_BIC ? "BIC" : "AIC";
}

// Mensaje común cuando el modelo aún no está estimado
bool avisoSinModelo(const ModeloARp& m) {
  if (m.ok) return false;
  if (m.serie.count < N_MIN_AJUSTE) {
    char f[12];
    fmtFaltan(f, sizeof(f), m.serie.count);
    display.printf("\nCiclo de 24h: faltan\n%s\n", f);
  }
  else display.println("\nSxx singular (rezagos\ncolineales o serie\nconstante)");
  display.printf("\nHist: %d/%d", m.serie.count, N_VALORES);
  return true;
}

void dibujarPrincipal(const RtcDateTime& now, float temperatura, float humedad) {
  display.setTextSize(1);
  display.setCursor(28, 0);
  if (now.IsValid()) display.printf("%02d/%02d/%04d", now.Day(), now.Month(), now.Year());
  else display.print("Error RTC");

  display.setTextSize(2);
  display.setCursor(15, 10);
  if (now.IsValid()) display.printf("%02d:%02d:%02d", now.Hour(), now.Minute(), now.Second());
  else display.print("--:--:--");

  display.setTextSize(1);
  display.setCursor(0, 30);
  if (isnan(temperatura) || isnan(humedad)) display.print("Lect: Error SHT3X");
  else display.printf("Lect T:%.1fC H:%.0f%%", temperatura, humedad);

  display.setCursor(0, 41);
  if (arT.ok && arH.ok) display.printf("ARp  T:%.1fC H:%.0f%%", arT.predSig, arH.predSig);
  else {
    char f[12];
    fmtFaltan(f, sizeof(f), arT.serie.count);
    display.printf("ARp: faltan %s", f);
  }

  display.setCursor(0, 54);
  display.print(sdOK ? "SD:OK" : "SD:ERR");
  if (arT.ok && arH.ok) display.printf("  p: T=%d H=%d", arT.p, arH.p);
  else                  display.print("  [BTN] AR(p)");
}

// Coeficientes del modelo
void dibujarModelo(const ModeloARp& m) {
  char s[16];
  display.setTextSize(1);
  display.setCursor(0, 0);
  if (!m.ok) { display.printf("AR(p) %s\n", m.nombre); avisoSinModelo(m); return; }

  display.printf("AR(%d) %s\n", m.p, m.nombre);
  display.printf("c = %.6f\n", m.c);
  for (int i = 0; i < m.p; i++) {
    display.printf("%d:%+.4f", i + 1, m.phi[i]);
    display.print((i % 2 == 0 && i + 1 < m.p) ? " " : "\n");
  }
  fmt(s, sizeof(s), m.predSig, 2);
  display.printf("Pred +%dm: %s %s\n", INTERVALO_MIN, s, m.unidad);
  // Último renglón solo si cabe (p <= 6)
  if (display.getCursorY() <= SCREEN_HEIGHT - 8)
    display.printf("Ord:%s Reaj:%dm", nombreCriterio(), minutosReajuste());
}

// Estacionariedad, media, varianza y comparación con persistencia
void dibujarDiagnostico(const ModeloARp& m) {
  char s[16];
  display.setTextSize(1);
  display.setCursor(0, 0);
  if (m.ok) display.printf("AR(%d) %s diagnostico\n", m.p, m.letra);
  else      display.printf("AR(p) %s diagnostico\n", m.letra);
  if (avisoSinModelo(m)) return;
  display.printf("Suma phi = %.5f\n", m.sumaPhi);
  display.printf("max|lam| = %.5f\n", m.radioMax);
  display.printf("Estacion.: %s\n", m.estacionario() ? "SI |lam|<1" : "NO");
  fmt(s, sizeof(s), m.media(), 2);
  display.printf("mu = %s %s\n", s, m.unidad);
  display.printf("sigma2 = %.6f\n", m.sigma2);
  display.printf("Filas n = %d\n", m.nFilas);
  fmt(s, sizeof(s), m.mejoraPers(), 1);
  display.printf("vs persist: %s%%", s);
}

void dibujarErrores(const ModeloARp& m) {
  display.setTextSize(1);
  display.setCursor(0, 0);
  if (m.ok) display.printf("AR(%d) %s  errores\n", m.p, m.letra);
  else      display.printf("AR(p) %s  errores\n", m.letra);
  display.println("       Ajuste  1 paso");
  bool a = m.ok;
  filaTabla("MAE",   a ? m.ajuste.mae()  : NAN, m.unPaso.mae(),  4);
  filaTabla("RMSE",  a ? m.ajuste.rmse() : NAN, m.unPaso.rmse(), 4);
  filaTabla("MAPE%", a ? m.ajuste.mape() : NAN, m.unPaso.mape(), 3);
  filaTabla("R2",    a ? m.ajuste.r2()   : NAN, m.unPaso.r2(),   4);
  display.printf("%-5s%8lu%8lu\n", "n", a ? (unsigned long)m.ajuste.n : 0UL, (unsigned long)m.unPaso.n);
  display.print("Ajuste=ventana N");
}

/*
 * dibujarGrafica
 * --------------
 *   Renglón 0  : "T AR(3) 23.4>23.6C"  = variable, orden, lectura actual > pronóstico +5 min
 *   Área       : lecturas (línea continua; cada columna = promedio de GRAF_AGRUPAR
 *                mediciones), predicción a 1 paso que se hizo para cada lectura
 *                (puntos, también promediada), pronóstico futuro (línea con una cruz en
 *                cada paso) y, si GRAF_Z > 0, banda de predicción (rayitas horizontales
 *                arriba y abajo de cada paso)
 *   Arriba     : una marca sobre cada punto predicho: triángulo invertido si el
 *                pronóstico aún se distingue de mu (|X^ - mu| >= GRAF_TOL_MEDIA),
 *                punto si ya llegó a la media
 *   Bajo el eje: marcas de tiempo hacia atrás (cada 1, 2, 3, 6... h según GRAF_AGRUPAR)
 *                y un triángulo donde empieza el pronóstico
 *   Pie        : mínimo..máximo de lo que se ve (la escala agrega GRAF_MARGEN arriba
 *                y abajo), separación de las marcas ("|=3h")
 *                y horizonte del pronóstico
 */
void dibujarGrafica(const ModeloARp& m) {
  const int Y0 = 10, Y1 = 52;                 // área de la gráfica
  const int XA = GRAF_HIST - 1;               // x de "ahora" (última lectura)
  const int nh = m.histCount;
  const int MUESTRAS_HORA = 60 / INTERVALO_MIN;

  // Pronóstico h = 1..GRAF_FUT_PASOS y su error estándar
  // (trayectoria recursiva del AR: fut[h] = X^(t+h); índice 0 sin uso)
  float fut[GRAF_FUT_PASOS + 1], se[GRAF_FUT_PASOS + 1];
  m.trayectoria(fut + 1, GRAF_FUT_PASOS);
  m.errorTrayectoria(se + 1, GRAF_FUT_PASOS);
  fut[0] = se[0] = NAN;
  const float mu = m.media();                           // NAN si no es estacionario

  // Historia compactada: cada columna = promedio de GRAF_AGRUPAR mediciones.
  // La columna XA tiene las más recientes; hacia la izquierda, las más antiguas.
  float colReal[GRAF_HIST], colPred[GRAF_HIST];
  int nCol = 0;
  for (int k = 0; k < GRAF_HIST; k++) {
    const int fin = nh - 1 - k * GRAF_AGRUPAR;          // medición más reciente de la columna
    if (fin < 0) break;
    double sr = 0, sp = 0;
    int cr = 0, cp = 0;
    for (int j = 0; j < GRAF_AGRUPAR && fin - j >= 0; j++) {
      const float r = m.histRealAt(fin - j), p = m.histPredAt(fin - j);
      if (!isnan(r)) { sr += r; cr++; }
      if (!isnan(p)) { sp += p; cp++; }
    }
    colReal[XA - k] = cr ? (float)(sr / cr) : NAN;
    colPred[XA - k] = cp ? (float)(sp / cp) : NAN;
    nCol++;
  }
  const int x0 = GRAF_HIST - nCol;                      // primera columna con datos

  // Escala vertical: lecturas, predicciones a 1 paso y pronóstico.
  // La banda NO entra en la escala (se recorta) para no aplastar las lecturas.
  float mn = INFINITY, mx = -INFINITY;
  auto incluir = [&](float y) { if (!isnan(y)) { if (y < mn) mn = y; if (y > mx) mx = y; } };
  for (int x = x0; x <= XA; x++) { incluir(colReal[x]); incluir(colPred[x]); }
  for (int h = 1; h <= GRAF_FUT_PASOS; h++) incluir(fut[h]);

  display.setTextSize(1);
  display.setCursor(0, 0);
  if (isinf(mn)) { display.printf("AR %s sin datos", m.letra); return; }

  // Escala fija (si está definida para esta variable)
  const bool escalaFija = !isnan(m.escMin) && !isnan(m.escMax) && m.escMax > m.escMin;
  if (escalaFija) { mn = m.escMin; mx = m.escMax; }

  // Encabezado: lectura actual > pronóstico a +INTERVALO_MIN
  const float real = (nh > 0) ? m.histRealAt(nh - 1) : NAN;
  char sr[12], sp[12];
  fmt(sr, sizeof(sr), real, 1);
  fmt(sp, sizeof(sp), fut[1], 1);
  if (m.ok) display.printf("%s AR(%d) %s>%s%s", m.letra, m.p, sr, sp, m.unidad);
  else      display.printf("%s %s%s (sin modelo)", m.letra, sr, m.unidad);

  // Separación de las marcas de tiempo: la primera de 1, 2, 3, 6, 12, 24 h
  // que deje al menos 10 px entre marcas.
  const float pxHora = (float)MUESTRAS_HORA / GRAF_AGRUPAR;
  const int opcionesHoras[] = {1, 2, 3, 6, 12, 24};
  int horasMarca = 24;
  for (int o : opcionesHoras) if (o * pxHora >= 10.0f) { horasMarca = o; break; }

  // Pie: rango de la escala (izquierda), separación de marcas y horizonte (derecha)
  char hz[8], hm[8];
  snprintf(hz, sizeof(hz), "+%dm", GRAF_FUT_PASOS * INTERVALO_MIN);
  display.setCursor(0, 57);
  display.printf("%.1f..%.1f%s", mn, mx, m.unidad);
  display.setCursor(SCREEN_WIDTH - 6 * (int)strlen(hz), 57);
  display.print(hz);
  snprintf(hm, sizeof(hm), "|=%dh", horasMarca);
  display.setCursor(SCREEN_WIDTH - 6 * ((int)strlen(hz) + 1 + (int)strlen(hm)), 57);
  display.print(hm);

  // Escala automática: rango mínimo y margen arriba/abajo de los datos
  if (!escalaFija) {
    if (mx - mn < GRAF_RANGO_MIN) {
      const float c = 0.5f * (mx + mn);
      mn = c - 0.5f * GRAF_RANGO_MIN;
      mx = c + 0.5f * GRAF_RANGO_MIN;
    }
    const float margen = GRAF_MARGEN * (mx - mn);
    mn -= margen;
    mx += margen;
  }

  // mapYLibre: sin límite (para la banda, que se recorta); mapY: dentro del área
  auto mapYLibre = [&](float y) -> int {
    float p = Y1 - (y - mn) / (mx - mn) * (Y1 - Y0);
    if (p < -100) p = -100;
    if (p > 200)  p = 200;
    return (int)lroundf(p);
  };
  auto mapY = [&](float y) -> int {
    int p = mapYLibre(y);
    return (p < Y0) ? Y0 : (p > Y1 ? Y1 : p);
  };

  // Regla de tiempo bajo el eje: una marca cada horasMarca h hacia atrás
  for (int k = 1; ; k++) {
    const int x = XA - (int)lroundf(k * horasMarca * pxHora);
    if (x < 0) break;
    display.drawFastVLine(x, Y1 + 1, 2, SSD1306_WHITE);
  }

  // Marcador "ahora" = inicio del pronóstico (triángulo bajo el eje)
  display.fillTriangle(XA, Y1 + 1, XA - 2, Y1 + 3, XA + 2, Y1 + 3, SSD1306_WHITE);

  // Historia: lecturas (línea) y predicción a 1 paso (puntos, una columna de cada dos)
  for (int x = x0; x <= XA; x++) {
    if (x > x0 && !isnan(colReal[x - 1]) && !isnan(colReal[x]))
      display.drawLine(x - 1, mapY(colReal[x - 1]), x, mapY(colReal[x]), SSD1306_WHITE);
    if (!isnan(colPred[x]) && ((XA - x) % 2 == 0)) display.drawPixel(x, mapY(colPred[x]), SSD1306_WHITE);
  }

  if (!m.ok || isnan(real)) return;

  // Banda de predicción: una rayita horizontal (3 px) arriba y abajo de cada
  // paso, sin líneas diagonales. Si cae fuera del área no se dibuja.
  if (GRAF_Z > 0) {
    for (int h = 1; h <= GRAF_FUT_PASOS; h++) {
      if (isnan(fut[h]) || isnan(se[h])) break;
      const int x = XA + h * GRAF_PX_PASO;
      const int ySup = mapYLibre(fut[h] + GRAF_Z * se[h]);
      const int yInf = mapYLibre(fut[h] - GRAF_Z * se[h]);
      if (ySup >= Y0 && ySup <= Y1) display.drawFastHLine(x - 1, ySup, 3, SSD1306_WHITE);
      if (yInf >= Y0 && yInf <= Y1) display.drawFastHLine(x - 1, yInf, 3, SSD1306_WHITE);
    }
  }

  // Pronóstico: línea continua desde la última lectura + cruz en cada paso.
  // (En la zona futura no hay lecturas, así que no se confunde con ellas.)
  int xp = XA, yp = mapY(real);
  for (int h = 1; h <= GRAF_FUT_PASOS; h++) {
    if (isnan(fut[h])) break;
    const int x = XA + h * GRAF_PX_PASO, y = mapY(fut[h]);
    display.drawLine(xp, yp, x, y, SSD1306_WHITE);
    display.drawFastHLine(x - 1, y, 3, SSD1306_WHITE);
    display.drawFastVLine(x, y - 1, 3, SSD1306_WHITE);
    // Marca arriba del área sobre cada punto predicho:
    //   triángulo invertido = el pronóstico aún se distingue de la media mu
    //   punto               = ya llegó a mu (diferencia < GRAF_TOL_MEDIA)
    const bool distintoDeMu = isnan(mu) || fabsf(fut[h] - mu) >= GRAF_TOL_MEDIA;
    if (distintoDeMu) display.fillTriangle(x - 1, Y0 - 2, x + 1, Y0 - 2, x, Y0 - 1, SSD1306_WHITE);
    else              display.drawPixel(x, Y0 - 2, SSD1306_WHITE);
    xp = x; yp = y;
  }
}

// Tabla de selección del orden: AIC(p) - AIC_min, en dos columnas.
// '*' = mínimo AIC, 'b' = mínimo BIC, '<' = orden en uso (si difiere).
void dibujarOrden(const ModeloARp& m) {
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.printf("Orden %s AIC:%d BIC:%d\n", m.letra, m.pAic, m.pBic);
  if (!m.selOk) { avisoSinModelo(m); return; }
  display.println(" p   dAIC   p   dAIC");

  const double aMin = m.aic[m.pAic];
  const int filas = (P_MAX + 1) / 2;
  for (int r = 0; r < filas; r++) {
    for (int col = 0; col < 2; col++) {
      int q = r + 1 + col * filas;
      if (q > P_MAX) break;
      char s[10];
      double d = m.aic[q] - aMin;
      if (isnan(d)) snprintf(s, sizeof(s), "--");
      else if (d > 9999.0) snprintf(s, sizeof(s), ">9999");
      else snprintf(s, sizeof(s), "%.1f", d);
      char marca = ' ';
      if (q == m.pAic) marca = '*';
      else if (q == m.pBic) marca = 'b';
      else if (m.ok && q == m.p) marca = '<';
      display.printf("%2d%7s%c", q, s, marca);
      if (col == 0) display.print(" ");
    }
    display.print("\n");
  }
  display.setCursor(0, SCREEN_HEIGHT - 8);
  display.printf("n=%d uso:%s p=%d", m.nSel, nombreCriterio(), m.ok ? m.p : 0);
}

// PACF muestral (barras) con bandas +-1.96/sqrt(N): identifica el orden p
void dibujarPACF(const ModeloARp& m) {
  const int Y0 = 10, Y1 = SCREEN_HEIGHT - 1;
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.printf("PACF %s  p_pacf=%d", m.letra, m.pPacf);
  if (!m.selOk) { avisoSinModelo(m); return; }

  auto mapY = [&](float r) -> int {
    if (r > 1) r = 1;
    if (r < -1) r = -1;
    return Y0 + (int)lroundf((1.0f - r) * 0.5f * (Y1 - Y0));
  };
  const int y0 = mapY(0), yb1 = mapY(m.banda), yb2 = mapY(-m.banda);
  display.drawFastHLine(0, y0, SCREEN_WIDTH, SSD1306_WHITE);
  for (int x = 0; x < SCREEN_WIDTH; x += 4) {
    display.drawPixel(x, yb1, SSD1306_WHITE);
    display.drawPixel(x, yb2, SSD1306_WHITE);
  }

  const int ancho = SCREEN_WIDTH / P_MAX;
  for (int k = 1; k <= P_MAX; k++) {
    if (isnan(m.pacf[k])) continue;
    int x = (k - 1) * ancho + 1;
    int w = ancho - 3 > 1 ? ancho - 3 : 1;
    int y = mapY((float)m.pacf[k]);
    if (y < y0) display.fillRect(x, y, w, y0 - y + 1, SSD1306_WHITE);
    else        display.drawRect(x, y0, w, y - y0 + 1, SSD1306_WHITE);
  }
}

void dibujarPantalla(const RtcDateTime& now, float temperatura, float humedad) {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  if (pantalla == 0) {
    dibujarPrincipal(now, temperatura, humedad);
  } else {
    const ModeloARp& m = ((pantalla - 1) / SUBPANTALLAS == 0) ? arT : arH;
    switch ((pantalla - 1) % SUBPANTALLAS) {
      case 0: dibujarModelo(m);      break;
      case 1: dibujarDiagnostico(m); break;
      case 2: dibujarErrores(m);     break;
      case 3: dibujarGrafica(m);     break;
      case 4: dibujarOrden(m);       break;
      case 5: dibujarPACF(m);        break;
    }
  }
  display.display();
}

// ============================================================
// PULSADOR (sondeo con antirrebote, corta / larga)
// ============================================================
void leerBoton() {
  static bool estadoEstable = HIGH, ultimoCrudo = HIGH;
  static unsigned long cambioMs = 0, presionadoMs = 0;
  static bool largaAtendida = false;

  bool crudo = digitalRead(PIN_BOTON);
  unsigned long ahora = millis();
  if (crudo != ultimoCrudo) { ultimoCrudo = crudo; cambioMs = ahora; }

  if ((ahora - cambioMs) > DEBOUNCE_MS && crudo != estadoEstable) {
    estadoEstable = crudo;
    if (estadoEstable == LOW) {                  // se presionó
      presionadoMs = ahora;
      largaAtendida = false;
    } else if (!largaAtendida) {                 // se soltó: pulsación corta
      pantalla = (pantalla + 1) % NUM_PANTALLAS; // tras la última vuelve a 0
      redibujar = true;
      ultimoBotonMs = ahora;
    }
  }

  // Pulsación larga: se atiende mientras se mantiene presionado
  if (estadoEstable == LOW && !largaAtendida && (ahora - presionadoMs) >= PULSACION_LARGA_MS) {
    largaAtendida = true;
    pantalla = 0;
    redibujar = true;
    ultimoBotonMs = ahora;
  }

  // Sin actividad: regresar a la pantalla principal
  if (pantalla != 0 && (ahora - ultimoBotonMs) >= TIMEOUT_PANTALLA_MS) {
    pantalla = 0;
    redibujar = true;
  }
}

// ============================================================
// SALIDA SERIAL, SD Y ESP-NOW
// ============================================================
void imprimirBloque(const ModeloARp& m) {
  Serial.printf("--- %s (real = %.2f %s) ---\n", m.nombre, m.serie.ultimo(), m.unidad);
  if (!m.ok) { Serial.printf("Modelo no estimado (hist %d/%d)\n", m.serie.count, N_MIN_AJUSTE); return; }
  Serial.printf("Modelo AR(%d) ajustado con N=%d  (reajuste en %d min)\n",
                m.p, m.nAjuste, minutosReajuste());

  // Selección del orden
  Serial.println("Estimador: MCO por QR (Eigen); seleccion con una QR de Householder");
  Serial.printf("Seleccion (n=%d): p_AIC=%d  p_BIC=%d  p_PACF=%d  -> AR(%d) [%s]\n",
                m.nSel, m.pAic, m.pBic, m.pPacf, m.p, nombreCriterio());
  Serial.println("  p        AIC          BIC        RMSE     PACF");
  for (int q = 1; q <= P_MAX; q++)
    Serial.printf("  %-2d %12.4f %12.4f %11.6f %+8.4f%s\n", q, m.aic[q], m.bic[q], m.rmseSel[q], m.pacf[q],
                  q == m.p ? "  <" : "");
  Serial.printf("  Banda PACF 95%% = +-%.5f\n", m.banda);

  // Modelo estimado
  Serial.printf("Numero de filas  = %d\n", m.nFilas);
  Serial.printf("Media Y          = %.8f\n", m.yMedia);
  for (int i = 0; i < m.p; i++) Serial.printf("Media X%-2d        = %.8f\n", i + 1, m.xMedia[i]);
  Serial.printf("Intercepto c     = %.8f\n", m.c);
  for (int i = 0; i < m.p; i++) Serial.printf("phi_%-2d           = %.8f\n", i + 1, m.phi[i]);
  Serial.printf("Modelo: %s(t) = %.8f", m.letra, m.c);
  for (int i = 0; i < m.p; i++) Serial.printf(" + (%.8f)*%s(t-%d)", m.phi[i], m.letra, i + 1);
  Serial.println();

  // Estacionariedad
  Serial.printf("Suma phi = %.8f   max|lambda| = %.8f  (%s)\n", m.sumaPhi, m.radioMax,
                m.estacionario() ? "estacionario" : "NO estacionario");
  Serial.print("Raices lambda:");
  for (int i = 0; i < m.p; i++) {
    double re = m.raices[i].real(), im = m.raices[i].imag();
    if (fabs(im) < 1e-9) Serial.printf(" %.6f", re);
    else Serial.printf(" %.6f%+.6fi", re, im);
  }
  Serial.println();
  Serial.printf("mu = c/(1-sum phi) = %.6f   sigma2 = %.8f\n", m.media(), m.sigma2);
  Serial.printf("AIC gaussiano (formula del MA, k=p+2, n=%d) = %.3f\n", m.nFilas, m.aicGauss());

  // Errores
  Serial.printf("Ajuste   RMSE=%.6f MAE=%.6f R2=%.6f  (persistencia RMSE=%.6f, mejora %.2f%%)\n",
                m.ajuste.rmse(), m.ajuste.mae(), m.ajuste.r2(), m.rmsePers, m.mejoraPers());
  Serial.printf("1 paso   pred usada=%.4f (AR%d)  RMSE=%.6f MAE=%.6f MAPE=%.4f%% R2=%.6f n=%lu\n",
                m.predEval, m.pEval, m.unPaso.rmse(), m.unPaso.mae(), m.unPaso.mape(), m.unPaso.r2(),
                (unsigned long)m.unPaso.n);
  float fut[GRAF_FUT_PASOS];
  m.trayectoria(fut, GRAF_FUT_PASOS);
  Serial.printf("Pronostico h=1..%d (cada %d min):", GRAF_FUT_PASOS, INTERVALO_MIN);
  for (int h = 0; h < GRAF_FUT_PASOS; h++) Serial.printf(" %.3f", fut[h]);
  Serial.println();
}

void imprimirMetricas(const RtcDateTime& t) {
  Serial.println("=======================================================");
  Serial.printf("AR(p) | %02d/%02d/%04d %02d:%02d | cada %d min | hist %d/%d\n",
                t.Day(), t.Month(), t.Year(), t.Hour(), t.Minute(), INTERVALO_MIN, arT.serie.count, N_VALORES);
  imprimirBloque(arT);
  imprimirBloque(arH);
  Serial.println("=======================================================");
}

// Columnas p, c, phi_1..phi_PMAX de una variable (vacías si no aplica)
void escribirParametros(File& f, const ModeloARp& m, bool ultimo) {
  if (m.ok) f.printf("%d,%.8f", m.p, m.c); else f.print(",");
  for (int i = 0; i < P_MAX; i++) {
    if (m.ok && i < m.p) f.printf(",%.8f", m.phi[i]);
    else f.print(",");
  }
  f.print(ultimo ? "\n" : ",");
}

void guardarSD(const RtcDateTime& now, float refT, float refH, float t, float h) {
  if (!sdOK) return;

  // Mismo formato que los otros sketches; el pronóstico guardado es el que
  // el AR(p) hizo para ESTA muestra.
  File f = SD.open("/datos_clima.csv", FILE_APPEND);
  if (f) {
    f.printf("%02d/%02d/%04d,%02d:%02d:%02d,%.2f,%.2f,%.2f,%.2f,",
             now.Day(), now.Month(), now.Year(), now.Hour(), now.Minute(), now.Second(),
             refT, refH, t, h);
    if (!isnan(arT.predEval) && !isnan(arH.predEval)) f.printf("%.2f,%.2f\n", arT.predEval, arH.predEval);
    else f.print(",\n");
    f.close();
  } else {
    Serial.println("-> Error abriendo datos_clima.csv");
  }

  // Pronósticos y parámetros del modelo en cada muestra
  f = SD.open("/modelo_ar_p.csv", FILE_APPEND);
  if (f) {
    if (f.size() == 0) {
      f.print("Fecha,Hora,T,H,T_pred,H_pred");
      for (const char* v : {"T", "H"}) {
        f.printf(",p_%s,c_%s", v, v);
        for (int i = 1; i <= P_MAX; i++) f.printf(",phi%d_%s", i, v);
      }
      f.println();
    }
    f.printf("%02d/%02d/%04d,%02d:%02d:%02d,%.2f,%.2f,",
             now.Day(), now.Month(), now.Year(), now.Hour(), now.Minute(), now.Second(), t, h);
    if (isnan(arT.predEval)) f.print(","); else f.printf("%.4f,", arT.predEval);
    if (isnan(arH.predEval)) f.print(","); else f.printf("%.4f,", arH.predEval);
    escribirParametros(f, arT, false);
    escribirParametros(f, arH, true);
    f.close();
  }
}

void enviarTelemetria(float t, float h) {
  if (!USAR_ESPNOW || !espnowOK) return;
  datosTelemetria.contador++;
  datosTelemetria.uptime_ms   = millis();
  datosTelemetria.temperatura = t;
  datosTelemetria.humedad     = h;
  datosTelemetria.heap_libre  = ESP.getFreeHeap();
  datosTelemetria.estado      = !sdOK ? 2 : ((arT.ok && arH.ok) ? 0 : 1);
  // ESP_OK solo indica que el paquete entró a la cola de envío, no que llegó.
  esp_err_t r = esp_now_send(macReceptor, (uint8_t*)&datosTelemetria, sizeof(datosTelemetria));
  Serial.println(r == ESP_OK ? "-> ESP-NOW: paquete en cola de envio"
                             : "-> ESP-NOW: error en el envio");
}

// ============================================================
// CAPTURA DE PANTALLA (BMP en la SD y PBM por Serial)
// ============================================================
// Búfer de Adafruit_SSD1306: 1 bit por píxel, en "páginas" de 8 renglones:
//   byte = buffer[x + (y / 8) * SCREEN_WIDTH],  bit = y % 8   (1 = encendido)
bool pixelPantalla(const uint8_t* buf, int x, int y) {
  return buf[x + (y / 8) * SCREEN_WIDTH] & (1 << (y & 7));
}

// Tamaño exacto del .bmp: 62 bytes de cabecera + filas alineadas a 4 bytes
#define TAM_CAPTURA_BMP  (62u + (((SCREEN_WIDTH * ESCALA_CAPTURA + 31) / 32) * 4u) * (SCREEN_HEIGHT * ESCALA_CAPTURA))

// BMP de 1 bit por píxel con paleta de 2 colores (COLOR_CAPTURA_FONDO / _PIXEL),
// escalado x ESCALA_CAPTURA
bool guardarCapturaBMP(const uint8_t* buf, const char* ruta) {
  const int S = ESCALA_CAPTURA;
  const int W = SCREEN_WIDTH * S, H = SCREEN_HEIGHT * S;
  uint8_t fila[((SCREEN_WIDTH * ESCALA_CAPTURA + 31) / 32) * 4];   // filas alineadas a 4 bytes
  const uint32_t tamDatos = (uint32_t)sizeof(fila) * H;
  const uint32_t inicio   = 14 + 40 + 8;                            // cabeceras + paleta

  uint8_t cab[62] = {0};
  auto le16 = [&](int i, uint16_t v) { cab[i] = v & 0xFF; cab[i + 1] = v >> 8; };
  auto le32 = [&](int i, uint32_t v) { for (int k = 0; k < 4; k++) cab[i + k] = (v >> (8 * k)) & 0xFF; };
  cab[0] = 'B'; cab[1] = 'M';
  le32(2, inicio + tamDatos);        // tamaño del archivo
  le32(10, inicio);                  // dónde empiezan los píxeles
  le32(14, 40);                      // cabecera DIB (BITMAPINFOHEADER)
  le32(18, W);
  le32(22, H);                       // alto positivo: filas de abajo hacia arriba
  le16(26, 1);                       // planos
  le16(28, 1);                       // bits por píxel
  le32(34, tamDatos);
  le32(38, 2835); le32(42, 2835);    // 72 ppp
  le32(46, 2);                       // colores en la paleta
  // Paleta (B, G, R, 0): índice 0 = fondo (apagado), índice 1 = píxel (encendido)
  auto color = [&](int i, uint32_t rgb) {
    cab[i] = rgb & 0xFF; cab[i + 1] = (rgb >> 8) & 0xFF; cab[i + 2] = (rgb >> 16) & 0xFF;
  };
  color(54, COLOR_CAPTURA_FONDO);
  color(58, COLOR_CAPTURA_PIXEL);

  File f = SD.open(ruta, FILE_WRITE);
  if (!f) { Serial.println("-> Captura: no se pudo crear el archivo"); return false; }
  size_t escritos = f.write(cab, sizeof(cab));
  for (int r = H - 1; r >= 0; r--) {                     // el BMP empieza por la fila de abajo
    memset(fila, 0, sizeof(fila));
    const int y = r / S;
    for (int xo = 0; xo < W; xo++)
      if (pixelPantalla(buf, xo / S, y)) fila[xo >> 3] |= 0x80 >> (xo & 7);
    escritos += f.write(fila, sizeof(fila));
  }
  f.flush();
  f.close();

  if (escritos != TAM_CAPTURA_BMP) {
    Serial.printf("-> Captura: solo se escribieron %u de %u bytes\n",
                  (unsigned)escritos, (unsigned)TAM_CAPTURA_BMP);
    return false;
  }
  return true;
}

// Verificación: se vuelve a abrir el archivo y se revisa el tamaño exacto y la
// firma "BM" del BMP. (No se desmonta la SD: la usan también otros métodos.)
bool verificarCaptura(const char* ruta) {
  File v = SD.open(ruta, FILE_READ);
  if (!v) { Serial.println("-> Captura: el archivo no aparece en la tarjeta"); return false; }
  const size_t tam = v.size();
  uint8_t firma[2] = {0, 0};
  v.read(firma, 2);
  v.close();
  const bool ok = (tam == TAM_CAPTURA_BMP) && firma[0] == 'B' && firma[1] == 'M';
  Serial.printf("-> Captura: archivo de %u de %u bytes, firma %c%c -> %s\n",
                (unsigned)tam, (unsigned)TAM_CAPTURA_BMP,
                firma[0] ? firma[0] : '?', firma[1] ? firma[1] : '?', ok ? "OK" : "MAL");
  return ok;
}

// PBM de texto por Serial: copiar desde "P1" hasta antes de "FIN" y guardarlo
// como captura.pbm (lo abren GIMP, IrfanView, Python/PIL...). En PBM 1 = negro.
// El formato PBM solo admite blanco y negro: los colores aplican solo al .bmp.
void enviarCapturaSerial(const uint8_t* buf, const char* nombre) {
  Serial.println("-----INICIO CAPTURA-----");
  Serial.printf("P1\n# %s\n%d %d\n", nombre, SCREEN_WIDTH, SCREEN_HEIGHT);
  char linea[SCREEN_WIDTH / 2 + 1];
  for (int y = 0; y < SCREEN_HEIGHT; y++) {
    for (int mitad = 0; mitad < 2; mitad++) {            // 64 caracteres por línea
      for (int i = 0; i < SCREEN_WIDTH / 2; i++)
        linea[i] = pixelPantalla(buf, mitad * (SCREEN_WIDTH / 2) + i, y) ? '0' : '1';
      linea[SCREEN_WIDTH / 2] = '\0';
      Serial.println(linea);
    }
  }
  Serial.println("-----FIN CAPTURA-----");
}

void capturarPantalla(const RtcDateTime& now) {
  if (!ENABLE_SCREEN) return;
  const uint8_t* buf = display.getBuffer();

  char ruta[40];
  if (now.IsValid())
    snprintf(ruta, sizeof(ruta), "/cap_%04d%02d%02d_%02d%02d%02d.bmp",
             now.Year(), now.Month(), now.Day(), now.Hour(), now.Minute(), now.Second());
  else
    snprintf(ruta, sizeof(ruta), "/cap_%lu.bmp", (unsigned long)millis());

  // Escritura del BMP y verificación; si falla se borra el archivo y se
  // repite una vez. La SD sigue montada como la dejó setup().
  bool okSD = false;
  for (int intento = 1; intento <= 2 && sdOK && !okSD; intento++) {
    if (intento > 1) { Serial.println("-> Captura: reintento"); SD.remove(ruta); }
    okSD = guardarCapturaBMP(buf, ruta) && verificarCaptura(ruta);
  }
  Serial.printf("-> Captura %s: %s\n", ruta, okSD ? "guardada en la SD" : "NO se guardo en la SD");
  if (CAPTURA_SERIAL) enviarCapturaSerial(buf, ruta);

  // Confirmación: invertir la pantalla un instante (no modifica la imagen).
  // 1 parpadeo = guardada en la SD; 3 parpadeos = falló la SD.
  for (int i = 0; i < (okSD ? 1 : 3); i++) {
    display.invertDisplay(true);  delay(120);
    display.invertDisplay(false); delay(120);
  }
}

// Pulsador de captura (antirrebote); pide la captura al presionarlo
bool pedirCaptura = false;
void leerBotonCaptura() {
  static bool estable = HIGH, crudoAnt = HIGH;
  static unsigned long cambioMs = 0;
  const bool crudo = digitalRead(PIN_CAPTURA);
  const unsigned long ahora = millis();
  if (crudo != crudoAnt) { crudoAnt = crudo; cambioMs = ahora; }
  if ((ahora - cambioMs) > DEBOUNCE_MS && crudo != estable) {
    estable = crudo;
    if (estable == LOW) pedirCaptura = true;
  }
}

// ============================================================
// SETUP
// ============================================================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BOTON, INPUT_PULLUP);
  pinMode(PIN_CAPTURA, INPUT_PULLUP);

  datosTelemetria.contador = 0;

  // -- INICIAR PANTALLA E I2C --
  Wire.begin(I2C_SDA, I2C_SCL);
  if (ENABLE_SCREEN && display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("Iniciando Sistema...");
    display.display();
  }

  // -- INICIAR MICRO SD --
  if (!SD.begin(SD_CS)) {
    Serial.println("Fallo al montar la SD o no hay tarjeta.");
    if (ENABLE_SCREEN) { display.println("Error SD!"); display.display(); }
    delay(2000);
  } else {
    sdOK = true;
    if (ENABLE_SCREEN) { display.println("SD OK!"); display.display(); }
    Serial.println("Tarjeta SD iniciada correctamente.");

    File file = SD.open("/datos_clima.csv", FILE_APPEND);
    if (file) {
      if (file.size() == 0) {
        file.println("Fecha,Hora,temp_original,humedad_original,temp_corregida,humedad_corregida,temp_pronosticada,humedad_pronosticada");
      }
      file.close();
    }
  }

  // -- INICIAR RELOJ --
  Rtc.Begin();
  Rtc.SetIsWriteProtected(false);
  if (!Rtc.GetIsRunning()) Rtc.SetIsRunning(true);

  // -- INICIAR SHT3X --
  if (!sht31.begin(0x44)) Serial.println(F("Error: No se encontro el SHT3X."));

  // -- WIFI / NTP (solo si el RTC no tiene una hora válida) --
  WiFi.mode(WIFI_STA);                  // STA también es necesario para ESP-NOW
  RtcDateTime now = Rtc.GetDateTime();
  RtcDateTime fechaReferencia(2026, 10, 01, 10, 0, 0);

  if (!now.IsValid() || now < fechaReferencia) {
    if (ENABLE_SCREEN) { display.println("Buscando WiFi..."); display.display(); }
    WiFi.begin(ssid, password);
    int intentos = 0;
    while (WiFi.status() != WL_CONNECTED && intentos < 20) { delay(500); intentos++; }

    if (WiFi.status() == WL_CONNECTED) {
      configTime(gmtOffset_sec, daylightOffset_sec, ntpServer);
      struct tm timeinfo;
      if (getLocalTime(&timeinfo, 5000)) {
        RtcDateTime internetTime(timeinfo.tm_year + 1900, timeinfo.tm_mon + 1, timeinfo.tm_mday,
                                 timeinfo.tm_hour, timeinfo.tm_min, timeinfo.tm_sec);
        Rtc.SetDateTime(internetTime);
      }
      WiFi.disconnect();
    }
  }

  // -- PRECARGA DE LOS ÚLTIMOS N VALORES DESDE LA SD Y PRIMER AJUSTE --
  if (PRECARGAR_SD && sdOK) {
    if (ENABLE_SCREEN) { display.println("Precargando SD..."); display.display(); }
    precargarDesdeSD();
    if (necesitaAjuste()) ajustarModelos();
  }

  // -- INICIALIZAR ESP-NOW --
  if (USAR_ESPNOW) {
    if (esp_now_init() != ESP_OK) {
      Serial.println("Error inicializando ESP-NOW");
    } else {
      memset(&peerInfo, 0, sizeof(peerInfo));
      memcpy(peerInfo.peer_addr, macReceptor, 6);
      peerInfo.channel = 0;             // 0 = canal actual
      peerInfo.encrypt = false;
      espnowOK = (esp_now_add_peer(&peerInfo) == ESP_OK);
      if (!espnowOK) Serial.println("ESP-NOW: no se pudo agregar el receptor");
    }
  }
}

// ============================================================
// LOOP
// ============================================================
void loop() {
  static unsigned long ultimaLecturaMs = 0;
  static RtcDateTime now;
  static float ref_temperatura = NAN, ref_humedad = NAN, temperatura = NAN, humedad = NAN;

  leerBoton();   // se sondea en cada vuelta (~10 ms) para no perder pulsaciones
  leerBotonCaptura();

  if (millis() - ultimaLecturaMs >= 500) {
    ultimaLecturaMs = millis();
    redibujar = true;

    now = Rtc.GetDateTime();
    ref_temperatura = sht31.readTemperature();
    ref_humedad = sht31.readHumidity();

    // CORRECCIÓN DE DATOS (igual que en los otros sketches)
    temperatura = (5.301868409 + (0.702422691 * ref_temperatura));
    humedad = (32.60425363 + (0.6384588546 * ref_humedad));

    if (!ENABLE_SCREEN) {
      if (now.IsValid())
        Serial.printf("[%02d/%02d/%04d %02d:%02d:%02d] ", now.Day(), now.Month(), now.Year(),
                      now.Hour(), now.Minute(), now.Second());
      else Serial.print("[Error RTC] ");
      if (isnan(temperatura) || isnan(humedad)) Serial.print("Error SHT3X | ");
      else Serial.printf("T: %.1f C  H: %.0f %% | ", temperatura, humedad);
      if (arT.ok && arH.ok)
        Serial.printf("AR(%d) T: %.1f C  AR(%d) H: %.0f %% | ", arT.p, arT.predSig, arH.p, arH.predSig);
      Serial.println(sdOK ? "SD: OK" : "SD: ERROR");
    }

    // ==========================================
    // UNA MUESTRA CADA INTERVALO_MIN MINUTOS: AR(p), SD y ESP-NOW
    // ==========================================
    if (now.IsValid() && !isnan(temperatura) && !isnan(humedad)) {
      uint32_t muestraAbs = now.TotalSeconds() / (60UL * INTERVALO_MIN);
      // 0. Evalúa la predicción hecha para esta muestra, agrega la lectura y
      //    calcula el pronóstico siguiente. Devuelve false si el intervalo ya
      //    estaba registrado (p. ej. por la precarga).
      if (registrarMuestra(muestraAbs, temperatura, humedad)) {

        // 1. TX Serial
        Serial.printf(">>> TX: %02d/%02d/%04d,%02d:%02d:%02d,%.1f,%.0f\n",
                      now.Day(), now.Month(), now.Year(),
                      now.Hour(), now.Minute(), now.Second(), temperatura, humedad);

        // 2. SD (no espera a la re-estimación)
        if (GUARDAR_SD) {
          guardarSD(now, ref_temperatura, ref_humedad, temperatura, humedad);
        }

        // 3. Re-estimación periódica del modelo
        if (necesitaAjuste()) ajustarModelos();

        // 4. ESP-NOW (después del ajuste, para que "estado" esté al día)
        enviarTelemetria(temperatura, humedad);

        imprimirMetricas(now);
      }
    }
  }

  if (ENABLE_SCREEN && redibujar) {
    redibujar = false;
    dibujarPantalla(now, temperatura, humedad);
  }

  // Captura de pantalla: se toma del búfer ya dibujado (la imagen exacta de la OLED)
  if (pedirCaptura) {
    pedirCaptura = false;
    capturarPantalla(now);
  }

  delay(10);
}

// Pila de la tarea loopTask (setup + loop): 16 KB en lugar de los 8 KB por
// defecto (Eigen, printf con flotantes y gráficas). Es un macro que DEFINE una
// función: debe quedarse al final del archivo (ver nota junto a los #include).
SET_LOOP_TASK_STACK_SIZE(16 * 1024);
