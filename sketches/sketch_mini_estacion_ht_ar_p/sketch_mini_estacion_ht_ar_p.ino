/*
 * MINI ESTACIÓN T/H - MODELO AUTORREGRESIVO AR(p)
 * ===============================================
 * Implementación en ESP32 DevKit del cuaderno 08b_modelo_ar_p (generaliza
 * el sketch AR(1); con P_FIJO = 1 se reproduce el AR(1)):
 *
 *     X(t) = c + phi_1 X(t-1) + phi_2 X(t-2) + ... + phi_p X(t-p) + e(t)
 *
 *   1. Se toma una muestra cada INTERVALO_MIN = 5 minutos y se guardan en
 *      memoria los últimos N valores (288 = 24 h).
 *   2. SELECCIÓN DEL ORDEN p (cuaderno, "Selección del orden p"):
 *        - Se ajustan AR(1) ... AR(P_MAX) sobre LA MISMA muestra (se descartan
 *          los primeros P_MAX datos) y se calculan
 *              AIC = n ln(SSE/n) + 2k      BIC = n ln(SSE/n) + k ln(n),  k = p+1
 *        - PACF muestral (Durbin-Levinson) con bandas +-1.96/sqrt(N).
 *        - Se usa el p que minimiza el criterio elegido (CRITERIO_BIC), o un
 *          orden fijo si P_FIJO > 0.
 *   3. Estimación por mínimos cuadrados ordinarios con el p elegido
 *      (n = N - p filas, igual que el cuaderno):
 *          (Sxx)_ij = sum (X_i - Xm_i)(X_j - Xm_j)    (Sxy)_i = sum (X_i - Xm_i)(Y - Ym)
 *          Sxx phi = Sxy  (ecuaciones normales, Cholesky)    c = Ym - sum phi_i Xm_i
 *   4. Estacionariedad: raíces de  lambda^p - phi_1 lambda^(p-1) - ... - phi_p = 0
 *      (Durand-Kerner); estacionario si max|lambda| < 1.
 *      Media del proceso  mu = c / (1 - sum phi_i).
 *   5. Métricas de AJUSTE sobre la ventana (RMSE, MAE, MAPE, R2) y comparación
 *      contra el modelo de persistencia X(t) ~ X(t-1).
 *   6. En cada muestra se compara la lectura nueva contra la predicción a
 *      1 paso hecha en la muestra anterior: métricas FUERA DE MUESTRA.
 *   7. Pronóstico recursivo a h pasos:
 *          X^(t+h) = c + sum phi_i X^(t+h-i),   X^(t+j) = X(t+j) si j <= 0
 *
 * El primer ajuste se hace al completar un ciclo de 24 h (288 muestras); después
 * el modelo (orden y coeficientes) se re-estima en cada muestra (ventana móvil
 * de las últimas 24 h). Al arrancar se recargan los últimos N registros de
 * /datos_clima.csv.
 *
 * PANTALLAS (pulsador en PIN_BOTON contra GND):
 *   Principal -> [Temperatura: modelo, diagnóstico, errores, gráfica, orden AIC, PACF]
 *             -> [Humedad:     modelo, diagnóstico, errores, gráfica, orden AIC, PACF]
 *             -> Principal
 *   - Pulsación corta : siguiente pantalla (después de la última regresa a la principal).
 *   - Pulsación larga : regresa directo a la pantalla principal.
 *   - Sin pulsar durante TIMEOUT_PANTALLA_MS: regresa a la principal.
 */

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
#include <complex>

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

// --- 5. CONFIGURACIÓN ESP-NOW ---
typedef struct {
  uint32_t contador;      // se incrementa en cada envío
  uint32_t uptime_ms;     // millis() del emisor
  float    temperatura;   // sensor
  float    humedad;       // humedad
  uint32_t heap_libre;    // ESP.getFreeHeap() del emisor
  uint8_t  estado;        // 0=ok, 1=advertencia, 2=error
} __attribute__((packed)) Telemetria;

Telemetria datosTelemetria;
uint8_t macReceptor[] = {0x70, 0x4B, 0xCA, 0x23, 0xB7, 0xBC};
esp_now_peer_info_t peerInfo;

// --- 6. PULSADOR ---
// Pulsador entre PIN_BOTON y GND (se usa la resistencia pull-up interna).
// Alternativa sin cableado: usar el botón BOOT de la DevKit (GPIO 0).
#define PIN_BOTON              32
#define DEBOUNCE_MS            40
#define PULSACION_LARGA_MS     800
#define TIMEOUT_PANTALLA_MS    60000UL

// --- 7. PARÁMETROS DEL MODELO ---
// INTERVALO_MIN : minutos entre muestras del modelo (el sensor se sigue leyendo
//                 cada 500 ms para la pantalla, pero al modelo, a la SD y a
//                 ESP-NOW solo entra una muestra cada INTERVALO_MIN minutos,
//                 alineada al reloj: hh:00, hh:05, hh:10, ...).
#define INTERVALO_MIN    5
#define MUESTRAS_DIA     (24 * 60 / INTERVALO_MIN)     // 288 muestras = 24 h
// N_VALORES     : valores en memoria por variable = ventana de ajuste (24 h).
// N_MIN_AJUSTE  : valores mínimos para estimar el AR(p). Se espera un ciclo
//                 completo de 24 h (288 muestras) antes de estimar el modelo y
//                 empezar a pronosticar el siguiente ciclo.
// MAX_HUECO_MUESTRAS: huecos <= este número de muestras se rellenan con el
//                 último valor; si son mayores se reinicia la serie.
#define N_VALORES          MUESTRAS_DIA
#define N_MIN_AJUSTE       MUESTRAS_DIA                // 288 muestras = 24 h
#define MAX_HUECO_MUESTRAS 3                           // 15 min
#define PRECARGAR_SD       true

// ORDEN DEL MODELO
// P_MAX        : orden máximo evaluado en la selección de p (cuaderno: 10).
//                La tabla de la pantalla "Orden" admite hasta 10.
// P_FIJO       : 0 -> el orden se elige automáticamente en cada ajuste.
//                1..P_MAX -> se usa siempre ese orden (1 = AR(1) del sketch anterior).
// CRITERIO_BIC : false -> se elige el p de menor AIC; true -> el de menor BIC
//                (más parsimonioso). Solo aplica si P_FIJO = 0.
#define P_MAX         10
#define P_FIJO        0
#define CRITERIO_BIC  false

static_assert(P_MAX >= 1 && P_MAX <= 10, "P_MAX debe estar entre 1 y 10");
static_assert(P_FIJO >= 0 && P_FIJO <= P_MAX, "P_FIJO debe estar entre 0 y P_MAX");
static_assert(N_MIN_AJUSTE > 3 * P_MAX, "Serie demasiado corta para evaluar P_MAX");
static_assert(N_MIN_AJUSTE <= N_VALORES, "N_MIN_AJUSTE no puede superar N_VALORES");

// Gráficas: GRAF_HIST muestras de historia (8 h) + GRAF_FUT de pronóstico (~2.7 h) = 128 px
#define GRAF_HIST  96
#define GRAF_FUT   (SCREEN_WIDTH - GRAF_HIST)

typedef std::complex<double> Complejo;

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

  // Copia la serie en orden cronológico a un arreglo lineal
  void copiar(float* out) const { for (int i = 0; i < count; i++) out[i] = get(i); }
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
// ÁLGEBRA PARA MCO
// ============================================================
// Arreglo lineal de trabajo (la serie en orden cronológico). Se comparte entre
// ambos modelos porque se estiman uno después del otro.
static float gLin[N_VALORES];

/*
 * productosCruzados
 * -----------------
 * Regresión Y(t) = c + sum_{i=1..k} phi_i X(t-i) con filas t = inicio..N-1.
 * Devuelve n (nº de filas) y llena, con desviaciones respecto a las medias:
 *   M  (k x k, renglón de largo k) = Sxx      b (k) = Sxy
 *   xm (k) = medias de X(t-i)   ym = media de Y   syy = sum (Y - Ym)^2
 * Como cada columna se centra con su propia media sobre las MISMAS filas, el
 * bloque superior-izquierdo p x p de M es el Sxx del AR(p) con esa muestra.
 */
static int productosCruzados(const float* v, int N, int k, int inicio,
                             double* M, double* b, double* xm, double& ym, double& syy) {
  int n = N - inicio;
  if (n <= k + 1) return 0;

  ym = 0;
  for (int i = 0; i < k; i++) xm[i] = 0;
  for (int t = inicio; t < N; t++) {
    ym += v[t];
    for (int i = 0; i < k; i++) xm[i] += v[t - 1 - i];
  }
  ym /= n;
  for (int i = 0; i < k; i++) xm[i] /= n;

  syy = 0;
  for (int i = 0; i < k; i++) { b[i] = 0; for (int j = 0; j < k; j++) M[i * k + j] = 0; }
  double d[P_MAX];
  for (int t = inicio; t < N; t++) {
    double dy = v[t] - ym;
    for (int i = 0; i < k; i++) d[i] = v[t - 1 - i] - xm[i];
    syy += dy * dy;
    for (int i = 0; i < k; i++) {
      b[i] += d[i] * dy;
      for (int j = 0; j <= i; j++) M[i * k + j] += d[i] * d[j];
    }
  }
  for (int i = 0; i < k; i++)
    for (int j = i + 1; j < k; j++) M[i * k + j] = M[j * k + i];
  return n;
}

/*
 * resolverSPD
 * -----------
 * Resuelve el bloque p x p de M (renglón de largo ld) * x = b por Cholesky.
 * Devuelve false si la matriz es singular o está muy mal condicionada
 * (rezagos casi colineales), equivalente al chequeo cond(Sxx) del cuaderno.
 */
static bool resolverSPD(const double* M, int ld, const double* b, int p, double* x) {
  double L[P_MAX * P_MAX];
  double diagMax = 0;
  for (int i = 0; i < p; i++) diagMax = fmax(diagMax, M[i * ld + i]);
  if (!(diagMax > 0)) return false;

  for (int i = 0; i < p; i++) {
    for (int j = 0; j <= i; j++) {
      double s = M[i * ld + j];
      for (int k = 0; k < j; k++) s -= L[i * P_MAX + k] * L[j * P_MAX + k];
      if (i == j) {
        if (s <= 1e-12 * diagMax) return false;
        L[i * P_MAX + i] = sqrt(s);
      } else {
        L[i * P_MAX + j] = s / L[j * P_MAX + j];
      }
    }
  }
  double z[P_MAX];
  for (int i = 0; i < p; i++) {                          // L z = b
    double s = b[i];
    for (int k = 0; k < i; k++) s -= L[i * P_MAX + k] * z[k];
    z[i] = s / L[i * P_MAX + i];
  }
  for (int i = p - 1; i >= 0; i--) {                     // L^T x = z
    double s = z[i];
    for (int k = i + 1; k < p; k++) s -= L[k * P_MAX + i] * x[k];
    x[i] = s / L[i * P_MAX + i];
  }
  return true;
}

/*
 * raicesCaracteristicas
 * ---------------------
 * Raíces de lambda^p - phi_1 lambda^(p-1) - ... - phi_p = 0 (Durand-Kerner).
 */
static void raicesCaracteristicas(const double* phi, int p, Complejo* z) {
  if (p == 1) { z[0] = Complejo(phi[0], 0); return; }
  auto evaluar = [&](Complejo x) {                       // Horner
    Complejo r(1, 0);
    for (int i = 0; i < p; i++) r = r * x - phi[i];
    return r;
  };
  const Complejo semilla(0.4, 0.9);
  z[0] = Complejo(1, 0);
  for (int i = 1; i < p; i++) z[i] = z[i - 1] * semilla;
  for (int iter = 0; iter < 500; iter++) {
    double cambio = 0;
    for (int i = 0; i < p; i++) {
      Complejo den(1, 0);
      for (int j = 0; j < p; j++) if (j != i) den *= (z[i] - z[j]);
      if (std::abs(den) < 1e-300) den = Complejo(1e-12, 0);
      Complejo delta = evaluar(z[i]) / den;
      z[i] -= delta;
      cambio = fmax(cambio, std::abs(delta));
    }
    if (cambio < 1e-13) break;
  }
}

// ============================================================
// MODELO AR(p) DE UNA VARIABLE (temperatura o humedad)
// ============================================================
struct ModeloARp {
  const char* nombre;
  const char* letra;     // "T" / "H"
  const char* unidad;
  float lo, hi;          // límites físicos del pronóstico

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
  int    nFilas = 0;                // n = N - p
  double xMedia[P_MAX], yMedia = 0;
  double phi[P_MAX], c = NAN;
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

  // --- Historia corta para la gráfica ---
  float histReal[GRAF_HIST];
  float histPred[GRAF_HIST];
  int   histHead = 0, histCount = 0;

  ModeloARp(const char* n, const char* l, const char* u, float lo_, float hi_)
    : nombre(n), letra(l), unidad(u), lo(lo_), hi(hi_) {}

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
  void seleccionar(const float* v, int N) {
    selOk = false;
    pAic = pBic = pPacf = 0;
    for (int q = 0; q <= P_MAX; q++) aic[q] = bic[q] = rmseSel[q] = NAN;

    double M[P_MAX * P_MAX], b[P_MAX], xm[P_MAX], ym, syy;
    nSel = productosCruzados(v, N, P_MAX, P_MAX, M, b, xm, ym, syy);
    if (nSel > 0) {
      double mejorA = INFINITY, mejorB = INFINITY;
      for (int q = 1; q <= P_MAX; q++) {
        double ph[P_MAX];
        if (!resolverSPD(M, P_MAX, b, q, ph)) continue;
        double sse = syy;                     // SSE = Syy - phi . Sxy
        for (int i = 0; i < q; i++) sse -= ph[i] * b[i];
        if (sse < 1e-12) sse = 1e-12;
        double ll = nSel * log(sse / nSel);
        aic[q] = ll + 2.0 * (q + 1);
        bic[q] = ll + (q + 1) * log((double)nSel);
        rmseSel[q] = sqrt(sse / nSel);
        if (aic[q] < mejorA) { mejorA = aic[q]; pAic = q; }
        if (bic[q] < mejorB) { mejorB = bic[q]; pBic = q; }
      }
      selOk = (pAic > 0);
    }

    // ACF (dividida entre N, igual que el cuaderno) y PACF por Durbin-Levinson
    double m = 0;
    for (int t = 0; t < N; t++) m += v[t];
    m /= N;
    double r[P_MAX + 1];
    for (int k = 0; k <= P_MAX; k++) {
      double s = 0;
      for (int t = 0; t + k < N; t++) s += (v[t] - m) * (v[t + k] - m);
      r[k] = s / N;
    }
    for (int q = 0; q <= P_MAX; q++) pacf[q] = NAN;
    banda = 1.96f / sqrtf((float)N);
    if (r[0] <= 1e-12) return;
    for (int k = P_MAX; k >= 0; k--) r[k] /= r[0];

    double ant[P_MAX], nue[P_MAX];
    pacf[0] = 1.0;
    for (int k = 1; k <= P_MAX; k++) {
      double pk;
      if (k == 1) {
        pk = r[1];
        nue[0] = pk;
      } else {
        double num = r[k], den = 1.0;
        for (int j = 0; j < k - 1; j++) { num -= ant[j] * r[k - 1 - j]; den -= ant[j] * r[j + 1]; }
        if (fabs(den) < 1e-12) break;
        pk = num / den;
        for (int j = 0; j < k - 1; j++) nue[j] = ant[j] - pk * ant[k - 2 - j];
        nue[k - 1] = pk;
      }
      pacf[k] = pk;
      if (fabs(pk) > banda) pPacf = k;
      for (int j = 0; j < k; j++) ant[j] = nue[j];
    }
  }

  // ---------- Estimación por MCO con el orden elegido ----------
  void estimar() {
    ok = false;
    nFilas = 0;
    if (serie.count < N_MIN_AJUSTE) return;

    const int N = serie.count;
    serie.copiar(gLin);
    const float* v = gLin;

    seleccionar(v, N);
    int q = (P_FIJO > 0) ? P_FIJO : (CRITERIO_BIC ? pBic : pAic);
    if (q < 1) return;

    // Sxx, Sxy, medias con n = N - q filas
    double M[P_MAX * P_MAX], b[P_MAX], syy;
    nFilas = productosCruzados(v, N, q, q, M, b, xMedia, yMedia, syy);
    if (nFilas == 0 || !resolverSPD(M, q, b, q, phi)) return;

    p = q;
    c = yMedia;
    sumaPhi = 0;
    for (int i = 0; i < p; i++) { c -= phi[i] * xMedia[i]; sumaPhi += phi[i]; }

    // Residuales del ajuste: RMSE, MAE, MAPE, R2 y persistencia
    ajuste.limpiar();
    double ssePers = 0;
    for (int t = p; t < N; t++) {
      double yh = c;
      for (int i = 0; i < p; i++) yh += phi[i] * v[t - 1 - i];
      ajuste.agregar(v[t], (float)yh);
      double ep = (double)v[t] - v[t - 1];
      ssePers += ep * ep;
    }
    sigma2   = (nFilas > p + 1) ? ajuste.sSq / (nFilas - p - 1) : NAN;
    rmsePers = sqrt(ssePers / nFilas);

    // Estacionariedad
    raicesCaracteristicas(phi, p, raices);
    radioMax = 0;
    for (int i = 0; i < p; i++) radioMax = fmax(radioMax, std::abs(raices[i]));
    ok = true;
  }

  // Pronóstico recursivo: out[h-1] = X^(t+h), h = 1..H
  void trayectoria(float* out, int H) const {
    if (!ok || serie.count < p) { for (int h = 0; h < H; h++) out[h] = NAN; return; }
    double w[P_MAX];                                  // w[i] = X(t-i)
    for (int i = 0; i < p; i++) w[i] = serie.get(serie.count - 1 - i);
    for (int h = 0; h < H; h++) {
      double x = c;
      for (int i = 0; i < p; i++) x += phi[i] * w[i];
      for (int i = p - 1; i > 0; i--) w[i] = w[i - 1];
      w[0] = x;
      float f = (float)x;
      if (f < lo) f = lo;
      if (f > hi) f = hi;
      out[h] = f;
    }
  }

  float pronostico1() const { float f; trayectoria(&f, 1); return f; }

  float histRealAt(int i) const { return histReal[(histHead - histCount + i + 2 * GRAF_HIST) % GRAF_HIST]; }
  float histPredAt(int i) const { return histPred[(histHead - histCount + i + 2 * GRAF_HIST) % GRAF_HIST]; }

  // Registra una lectura real. Si evaluar = true se acumula el error de la
  // predicción hecha para esta muestra.
  void actualizar(float x, bool evaluar) {
    predEval = evaluar ? predSig : NAN;
    pEval    = ok ? p : 0;
    if (!isnan(predEval)) unPaso.agregar(x, predEval);

    histReal[histHead] = x;
    histPred[histHead] = predEval;
    histHead = (histHead + 1) % GRAF_HIST;
    if (histCount < GRAF_HIST) histCount++;

    serie.push(x);
    estimar();
    predSig = pronostico1();
  }

  // Hubo un hueco largo: la serie deja de ser equiespaciada y se reinicia.
  // Las métricas a 1 paso acumuladas se conservan.
  void reiniciar() {
    serie.limpiar();
    histHead = histCount = 0;
    ok = selOk = false;
    p = 0;
    predSig = predEval = NAN;
  }
};

ModeloARp arT("Temperatura", "T", "C", -INFINITY, INFINITY);
ModeloARp arH("Humedad", "H", "%", 0.0f, 100.0f);

uint32_t ultimaMuestraAbs = 0;   // nº de intervalo (desde 2000-01-01) de la última muestra
bool     hayMuestra = false;

/*
 * registrarMuestra
 * ----------------
 * Agrega una muestra (una por intervalo de INTERVALO_MIN minutos) a ambas
 * variables manejando los huecos. Devuelve true si se procesó (intervalo nuevo).
 */
bool registrarMuestra(uint32_t muestraAbs, float t, float h) {
  if (hayMuestra) {
    int64_t salto = (int64_t)muestraAbs - (int64_t)ultimaMuestraAbs;
    if (salto == 0) return false;                       // mismo intervalo
    if (salto < 0 || salto > MAX_HUECO_MUESTRAS) {      // reloj hacia atrás o hueco largo
      Serial.printf("-> Hueco de %ld min: se reinicia la serie\n", (long)(salto * INTERVALO_MIN));
      arT.reiniciar();
      arH.reiniciar();
    } else {
      // Huecos cortos: se repite el último valor (sin evaluar errores)
      for (int64_t i = 1; i < salto; i++) {
        arT.actualizar(arT.serie.ultimo(), false);
        arH.actualizar(arH.serie.ultimo(), false);
      }
    }
  }
  arT.actualizar(t, true);
  arH.actualizar(h, true);
  ultimaMuestraAbs = muestraAbs;
  hayMuestra = true;
  return true;
}

/*
 * precargarDesdeSD
 * ----------------
 * Lee el final de /datos_clima.csv y vuelve a pasar los últimos ~N registros
 * por registrarMuestra(). Acepta los dos formatos usados por los sketches:
 *   Fecha,Hora,T,H                                     (sketch base)
 *   Fecha,Hora,T_orig,H_orig,T_corr,H_corr[,pred...]   (sketches GM / AR / este)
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
  if (display.getCursorY() <= SCREEN_HEIGHT - 8)
    display.printf("Orden: %s (max %d)", nombreCriterio(), P_MAX);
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

void dibujarGrafica(const ModeloARp& m) {
  const int Y0 = 10, Y1 = SCREEN_HEIGHT - 1;
  const int nh = m.histCount;

  float fut[GRAF_FUT];
  m.trayectoria(fut, GRAF_FUT);

  // Escala vertical automática
  float mn = INFINITY, mx = -INFINITY;
  auto incluir = [&](float y) { if (!isnan(y)) { if (y < mn) mn = y; if (y > mx) mx = y; } };
  for (int i = 0; i < nh; i++) { incluir(m.histRealAt(i)); incluir(m.histPredAt(i)); }
  for (int h = 0; h < GRAF_FUT; h++) incluir(fut[h]);

  display.setTextSize(1);
  display.setCursor(0, 0);
  if (isinf(mn)) { display.printf("AR %s sin datos", m.letra); return; }
  display.printf("AR%d %s %.1f-%.1f%s", m.p, m.letra, mn, mx, m.unidad);
  if (mx - mn < 0.5f) { float c = 0.5f * (mx + mn); mn = c - 0.25f; mx = c + 0.25f; }

  auto mapY = [&](float y) -> int { return Y1 - (int)lroundf((y - mn) / (mx - mn) * (Y1 - Y0)); };

  // Línea vertical punteada = "ahora"
  for (int y = Y0; y <= Y1; y += 3) display.drawPixel(GRAF_HIST - 1, y, SSD1306_WHITE);

  // Historia: real (línea) y predicción a 1 paso (puntos)
  int x0 = GRAF_HIST - nh;
  for (int i = 0; i < nh; i++) {
    if (i > 0)
      display.drawLine(x0 + i - 1, mapY(m.histRealAt(i - 1)), x0 + i, mapY(m.histRealAt(i)), SSD1306_WHITE);
    float p = m.histPredAt(i);
    if (!isnan(p) && (i % 2 == 0)) display.drawPixel(x0 + i, mapY(p), SSD1306_WHITE);
  }

  // Pronóstico futuro (línea discontinua)
  float prev = (nh > 0) ? m.histRealAt(nh - 1) : NAN;
  for (int h = 1; h <= GRAF_FUT; h++) {
    float f = fut[h - 1];
    if (!isnan(prev) && !isnan(f) && ((h / 2) % 2 == 0))
      display.drawLine(GRAF_HIST - 2 + h, mapY(prev), GRAF_HIST - 1 + h, mapY(f), SSD1306_WHITE);
    prev = f;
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

  // Sin actividad: regresar a la pantalla principal de captura
  if (pantalla != 0 && (ahora - ultimoBotonMs) >= TIMEOUT_PANTALLA_MS) {
    pantalla = 0;
    redibujar = true;
  }
}

// ============================================================
// SALIDA SERIAL Y SD
// ============================================================
void imprimirBloque(const ModeloARp& m) {
  Serial.printf("--- %s (real = %.2f %s) ---\n", m.nombre, m.serie.ultimo(), m.unidad);
  if (!m.ok) { Serial.printf("Modelo no estimado (hist %d/%d)\n", m.serie.count, N_MIN_AJUSTE); return; }

  // Selección del orden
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

  // Errores
  Serial.printf("Ajuste   RMSE=%.6f MAE=%.6f R2=%.6f  (persistencia RMSE=%.6f, mejora %.2f%%)\n",
                m.ajuste.rmse(), m.ajuste.mae(), m.ajuste.r2(), m.rmsePers, m.mejoraPers());
  Serial.printf("1 paso   pred usada=%.4f (AR%d)  RMSE=%.6f MAE=%.6f MAPE=%.4f%% R2=%.6f n=%lu\n",
                m.predEval, m.pEval, m.unPaso.rmse(), m.unPaso.mae(), m.unPaso.mape(), m.unPaso.r2(),
                (unsigned long)m.unPaso.n);
  Serial.printf("Pronostico t+1   = %.4f %s  (+%d min)\n", m.predSig, m.unidad, INTERVALO_MIN);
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

  // Parámetros del modelo en cada muestra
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

// ============================================================
// SETUP
// ============================================================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BOTON, INPUT_PULLUP);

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
        file.println("Fecha,Hora,temp_original,humedad_original,temp_correjida,humedad_correjida,temp_pronosticada,humedad_pronosticada");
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
  WiFi.mode(WIFI_STA);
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

  // -- PRECARGA DE LOS ÚLTIMOS N VALORES DESDE LA SD --
  if (PRECARGAR_SD && sdOK) {
    if (ENABLE_SCREEN) { display.println("Precargando SD..."); display.display(); }
    precargarDesdeSD();
  }

  // -- INICIALIZAR ESP-NOW --
  if (esp_now_init() != ESP_OK) {
    Serial.println("Error inicializando ESP-NOW");
    return;
  }
  memcpy(peerInfo.peer_addr, macReceptor, 6);
  peerInfo.channel = 0;
  peerInfo.encrypt = false;
  if (esp_now_add_peer(&peerInfo) != ESP_OK) Serial.println("Failed to add peer");
}

// ============================================================
// LOOP
// ============================================================
void loop() {
  static unsigned long ultimaLecturaMs = 0;
  static RtcDateTime now;
  static float ref_temperatura = NAN, ref_humedad = NAN, temperatura = NAN, humedad = NAN;

  leerBoton();   // se sondea en cada vuelta (~10 ms) para no perder pulsaciones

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
    // UNA MUESTRA CADA INTERVALO_MIN MINUTOS: AR(p), ESP-NOW y SD
    // ==========================================
    if (now.IsValid() && !isnan(temperatura) && !isnan(humedad)) {
      uint32_t muestraAbs = now.TotalSeconds() / (60UL * INTERVALO_MIN);
      // 0. Evalúa la predicción hecha para esta muestra, agrega la lectura,
      //    re-selecciona p, re-estima c y phi_i y calcula el pronóstico
      //    siguiente. Devuelve false si el intervalo ya estaba registrado
      //    (p. ej. por la precarga).
      if (registrarMuestra(muestraAbs, temperatura, humedad)) {
        imprimirMetricas(now);

        // 1. ESP-NOW
        datosTelemetria.contador++;
        datosTelemetria.uptime_ms = millis();
        datosTelemetria.temperatura = temperatura;
        datosTelemetria.humedad = humedad;
        datosTelemetria.heap_libre = ESP.getFreeHeap();
        datosTelemetria.estado = 0;
        esp_err_t result = esp_now_send(macReceptor, (uint8_t*)&datosTelemetria, sizeof(datosTelemetria));
        Serial.println(result == ESP_OK ? "-> ESP-NOW: Datos enviados con exito"
                                        : "-> ESP-NOW: Error en el envío");

        // 2. TX Serial
        Serial.printf(">>> TX: %02d/%02d/%04d,%02d:%02d:%02d,%.1f,%.0f\n",
                      now.Day(), now.Month(), now.Year(),
                      now.Hour(), now.Minute(), now.Second(), temperatura, humedad);

        // 3. MicroSD
        guardarSD(now, ref_temperatura, ref_humedad, temperatura, humedad);
      }
    }
  }

  if (ENABLE_SCREEN && redibujar) {
    redibujar = false;
    dibujarPantalla(now, temperatura, humedad);
  }

  delay(10);
}
