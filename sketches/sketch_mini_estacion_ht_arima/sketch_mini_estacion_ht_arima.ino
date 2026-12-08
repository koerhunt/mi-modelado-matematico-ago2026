/*
 * MINI ESTACIÓN T/H - MODELO ARIMA(p,d,q)
 * =======================================
 * Implementación en ESP32 DevKit del cuaderno 11_modelo_arima_datos_clima
 * (metodología Box-Jenkins):
 *
 *    W(t) = (1 - B)^d X(t)        (d = 1: W(t) = X(t) - X(t-1))
 *    W(t) = c + sum_{i=1..p} phi_i W(t-i) + e(t) + sum_{j=1..q} theta_j e(t-j)
 *
 *   1. Se toma una muestra cada INTERVALO_MIN = 5 minutos y se guardan en
 *      memoria los últimos N valores (288 = 24 h).
 *   2. Orden de integración: D_ORD = 1 (igual que el cuaderno, D = 1). Se
 *      admite 0, 1 o 2. La serie de trabajo es W = diferencia d-ésima de X.
 *   3. Término determinista (función tendencia() del cuaderno):
 *        d = 0 -> siempre constante c (media del proceso)
 *        d = 1 -> se evalúan las dos opciones: SIN deriva y CON deriva
 *                 (constante en W = pendiente lineal en X, trend="t")
 *        d = 2 -> sin constante
 *   4. Se ajustan ARIMA(p,d,q) con p = 0..P_MAX, q = 0..Q_MAX (cuaderno: 3 y 3)
 *      para cada opción de deriva y se elige el de menor AIC. Con ORDEN_FIJO
 *      se estima solo ARIMA(P_FIJO, D_ORD, Q_FIJO) (con y sin deriva).
 *   5. Estimación: el cuaderno usa statsmodels (máxima verosimilitud exacta).
 *      En el ESP32, sobre W, se usa Hannan-Rissanen + refinamiento CSS:
 *        a) Valores iniciales (Hannan-Rissanen, dos regresiones lineales):
 *             - AR(m) largo por mínimos cuadrados -> innovaciones estimadas.
 *             - Regresión de W(t) sobre [1, W(t-1..t-p), e(t-1..t-q)].
 *        b) Se exige parte AR ESTACIONARIA e INVERTIBILIDAD de la parte MA
 *           (raíces fuera del círculo unitario, matriz compañera), igual que
 *           enforce_stationarity / enforce_invertibility del cuaderno.
 *        c) Levenberg-Marquardt sobre SSE = sum e(t)^2 (verosimilitud
 *           gaussiana condicional, jacobiano analítico de la recursión CSS).
 *           Todos los candidatos se condicionan en las primeras P_MAX
 *           observaciones de W, así sus AIC usan el mismo n_ef = n - d - P_MAX.
 *      AIC = -2 logL + 2k,  BIC = -2 logL + k ln(n_ef),
 *      k = [c] + p + q + 1 (sigma2). El álgebra lineal usa Eigen.
 *   6. Predicción: se pronostica W recursivamente
 *        W(t+h) = c + sum_i phi_i W(t+h-i) + sum_{j=h..q} theta_j e(t+h-j)
 *      y se integra d veces para volver a la escala de X:
 *        d = 1:  X(t+h) = X(t+h-1) + W(t+h)
 *      -> sin deriva el pronóstico se estabiliza en un nivel; con deriva
 *         continúa con la pendiente c / (1 - sum phi) por paso.
 *   7. Métricas de AJUSTE (residuales CSS en la ventana) y FUERA DE MUESTRA a
 *      1 paso (en cada muestra se compara la lectura nueva con la predicción).
 *
 * El primer ajuste se hace al completar un ciclo de 24 h (288 muestras); después
 * el modelo se re-estima cada REAJUSTE_MUESTRAS muestras = 1 h (la duración se imprime
 * por Serial; mientras tanto la pantalla muestra "Estimando...").
 *
 * PANTALLAS (pulsador en PIN_BOTON contra GND):
 *   Principal -> [Temperatura: modelo, errores, gráfica, tabla AIC]
 *             -> [Humedad: modelo, errores, gráfica, tabla AIC] -> Principal
 *   - Pulsación corta : siguiente pantalla (después de la última regresa a la principal).
 *   - Pulsación larga : regresa directo a la pantalla principal.
 *   - Sin pulsar durante TIMEOUT_PANTALLA_MS: regresa a la principal.
 */

// Eigen (álgebra lineal). Librería "ArduinoEigen" de hideakitai, se instala
// desde el Gestor de Librerías del IDE de Arduino. Se incluye primero para
// evitar choques con macros de Arduino.
#define EIGEN_STACK_ALLOCATION_LIMIT 0
#include <ArduinoEigenDense.h>
using Eigen::MatrixXd;
using Eigen::VectorXd;

#include <WiFi.h>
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

// --- 5. PULSADOR ---
// Pulsador entre PIN_BOTON y GND (se usa la resistencia pull-up interna).
// Alternativa sin cableado: usar el botón BOOT de la DevKit (GPIO 0).
#define PIN_BOTON              32
#define DEBOUNCE_MS            40
#define PULSACION_LARGA_MS     800
#define TIMEOUT_PANTALLA_MS    60000UL

// --- 6. PARÁMETROS DEL MODELO ---
// INTERVALO_MIN : minutos entre muestras del modelo (el sensor se sigue leyendo
//                 cada 500 ms para la pantalla, pero al modelo y a la SD
//                 solo entra una muestra cada INTERVALO_MIN minutos,
//                 alineada al reloj: hh:00, hh:05, hh:10, ...).
#define INTERVALO_MIN    5
#define MUESTRAS_DIA     (24 * 60 / INTERVALO_MIN)     // 288 muestras = 24 h
// N_VALORES     : valores en memoria por variable = ventana de ajuste (24 h).
// N_MIN_AJUSTE  : valores mínimos para el primer ajuste (un ciclo de 24 h).
// REAJUSTE_MUESTRAS: cada cuántas muestras se re-estima el modelo (12 = 1 h).
// D_ORD         : orden de integración d (cuaderno: D = 1). Valores 0, 1 o 2.
// P_MAX, Q_MAX  : rejilla de órdenes evaluada (cuaderno: 3 y 3).
// ORDEN_FIJO    : true -> solo ARIMA(P_FIJO, D_ORD, Q_FIJO) (ORDEN_MANUAL del cuaderno).
// M_AR_HR       : orden del AR largo de Hannan-Rissanen (paso 1).
// MAX_HUECO_MUESTRAS: huecos <= este número de muestras se rellenan con el
//                 último valor; si son mayores se aplica REINICIAR_EN_HUECO.
#define N_VALORES          MUESTRAS_DIA
#define N_MIN_AJUSTE       MUESTRAS_DIA                // 288 muestras = 24 h
#define REAJUSTE_MUESTRAS  12
#define D_ORD              1
#define P_MAX              3
#define Q_MAX              3
#define ORDEN_FIJO         false
#define P_FIJO             2
#define Q_FIJO             1
#define M_AR_HR            10
#define MAX_HUECO_MUESTRAS 3                           // 15 min
#define PRECARGAR_SD       true
// REINICIAR_EN_HUECO: true  -> un hueco largo (o reloj hacia atrás) borra la serie.
//                     false -> se conserva la serie precargada de la SD y la
//                              muestra nueva se agrega a continuación.
#define REINICIAR_EN_HUECO false

#if D_ORD < 0 || D_ORD > 2
#error "D_ORD debe ser 0, 1 o 2"
#endif

// Optimización no lineal (refinamiento CSS con Levenberg-Marquardt)
// USAR_REFINAMIENTO_LM : false -> solo Hannan-Rissanen.
// LM_MAX_ITER          : iteraciones máximas.
// LM_TOL_REL           : se detiene si la mejora relativa del SSE es menor.
// LIMITE_RAIZ          : |raíz inversa| máxima aceptada (< 1 = estacionario / invertible).
//                        Es más estricto que en el sketch ARMA (0.995): W ya está
//                        diferenciada, así que una raíz AR casi unitaria en W indica
//                        sobre-diferenciación o cancelación AR/MA, y amplifica la
//                        deriva c / (1 - sum phi). Con 0.95 los órdenes elegidos en
//                        24 h de datos_clima coinciden con los de statsmodels.
#define USAR_REFINAMIENTO_LM true
#define LM_MAX_ITER          30
#define LM_TOL_REL           1e-9
#define LIMITE_RAIZ          0.95

// Gráficas: GRAF_HIST muestras de historia (8 h) + GRAF_FUT de pronóstico (~2.7 h) = 128 px
#define GRAF_HIST  96
#define GRAF_FUT   (SCREEN_WIDTH - GRAF_HIST)
#define H_MAX      GRAF_FUT                 // horizonte máximo de pronóstico

// Horizontes reportados por Serial (cuaderno: 5 min ... 2 h)
const int HORIZONTES[] = {1, 3, 6, 12, 24};
#define N_HORIZONTES (sizeof(HORIZONTES) / sizeof(HORIZONTES[0]))

// Opciones de término determinista: índice 0 = sin constante, 1 = con constante.
// d = 0 -> solo con constante; d = 1 -> ambas; d = 2 -> solo sin constante.
const bool DERIVA_PERMITIDA[2] = { D_ORD >= 1, D_ORD <= 1 };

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
// ESTIMACIÓN ARMA(p,q) SOBRE LA SERIE DIFERENCIADA  (Eigen)
// ============================================================
// Convención usada en todas las funciones:
//   w    : serie de trabajo W = (1-B)^d X (vector, w(0) = más antiguo)
//   cte  : true si el modelo lleva constante c
//   beta : parámetros = ([c], phi1..phip, theta1..thetaq); off = cte ? 1 : 0
//   e    : innovaciones / residuales e(t), mismo tamaño que w
//   t0   : primer instante con residual; e(t) = 0 para t < t0 (= P_MAX)

// Declaración adelantada: el IDE de Arduino genera los prototipos de las
// funciones justo antes de la primera función, que está antes de ModeloARIMA.
struct ModeloARIMA;

/*
 * minimosCuadrados
 * ----------------
 * beta que minimiza || X * beta - y ||^2, resuelto con QR (pivoteo de
 * columnas). Devuelve false si las columnas de X son linealmente dependientes.
 */
bool minimosCuadrados(const MatrixXd& X, const VectorXd& y, VectorXd& beta) {
  Eigen::ColPivHouseholderQR<MatrixXd> qr(X);
  if (qr.rank() < X.cols()) return false;
  beta = qr.solve(y);
  return true;
}

/*
 * residualesCSS  (y opcionalmente el jacobiano)
 * ---------------------------------------------
 * Para t = t0..n-1:
 *     e(t) = w(t) - [c] - sum_i phi_i w(t-i) - sum_j theta_j e(t-j)
 * con e(t) = 0 para t < t0. Devuelve SSE = sum e(t)^2, o INFINITY si la
 * recursión explota.
 *
 * Si J != nullptr, calcula también J(t, k) = d e(t) / d beta_k:
 *     g(t)   = -[1, w(t-1)..w(t-p), e(t-1)..e(t-q)]   (sin el 1 si no hay c)
 *     J(t,:) = g(t) - sum_j theta_j J(t-j,:)
 */
double residualesCSS(const VectorXd& w, int p, int q, bool cte, const VectorXd& beta,
                     int t0, VectorXd& e, MatrixXd* J) {
  const int n   = w.size();
  const int off = cte ? 1 : 0;
  e = VectorXd::Zero(n);
  if (J) *J = MatrixXd::Zero(n, off + p + q);

  for (int t = t0; t < n; t++) {
    double prediccion = cte ? beta(0) : 0.0;                              // c
    for (int i = 1; i <= p; i++) prediccion += beta(off + i - 1) * w(t - i);
    for (int j = 1; j <= q && t - j >= t0; j++)
      prediccion += beta(off + p + j - 1) * e(t - j);
    e(t) = w(t) - prediccion;
    if (!isfinite(e(t)) || fabs(e(t)) > 1e6) return INFINITY;

    if (J) {
      MatrixXd& Jm = *J;
      if (cte) Jm(t, 0) = -1.0;
      for (int i = 1; i <= p; i++) Jm(t, off + i - 1) = -w(t - i);
      for (int j = 1; j <= q; j++) Jm(t, off + p + j - 1) = (t - j >= t0) ? -e(t - j) : 0.0;
      for (int j = 1; j <= q && t - j >= t0; j++)
        Jm.row(t) -= beta(off + p + j - 1) * Jm.row(t - j);
    }
  }
  return e.squaredNorm();
}

/*
 * residualesARLargo (Hannan-Rissanen, paso 1)
 * -------------------------------------------
 * Ajusta w(t) = a0 + a1 w(t-1) + ... + am w(t-m) por mínimos cuadrados.
 * Sus residuales estiman las innovaciones: ehat(t) (= 0 para t < m).
 */
bool residualesARLargo(const VectorXd& w, int m, VectorXd& ehat) {
  const int n = w.size();
  const int filas = n - m;
  if (filas <= m + 1) return false;

  MatrixXd X(filas, m + 1);
  for (int r = 0; r < filas; r++) {
    const int t = m + r;
    X(r, 0) = 1.0;
    for (int j = 1; j <= m; j++) X(r, j) = w(t - j);
  }
  const VectorXd y = w.tail(filas);

  VectorXd a;
  if (!minimosCuadrados(X, y, a)) return false;

  ehat = VectorXd::Zero(n);
  ehat.tail(filas) = y - X * a;
  return true;
}

/*
 * valoresInicialesHR (Hannan-Rissanen, paso 2)
 * --------------------------------------------
 *       fila r de X = [1, w(t-1)..w(t-p), ehat(t-1)..ehat(t-q)]   (sin 1 si no hay c)
 *       y           = w(t)
 * Para q = 0 la regresión (desde t0) ya es el mínimo exacto del SSE condicional.
 */
bool valoresInicialesHR(const VectorXd& w, const VectorXd& ehat, int m, int p, int q,
                        bool cte, int t0, VectorXd& beta) {
  const int n   = w.size();
  const int off = cte ? 1 : 0;
  const int k   = off + p + q;
  beta = VectorXd::Zero(k);
  if (k == 0) return true;                      // ARIMA(0,d,0) sin constante: nada que estimar

  const int inicio = (q > 0) ? max(t0, m + q) : t0;
  const int filas = n - inicio;
  if (filas <= k + 1) return false;

  MatrixXd X(filas, k);
  for (int r = 0; r < filas; r++) {
    const int t = inicio + r;
    if (cte) X(r, 0) = 1.0;
    for (int i = 1; i <= p; i++) X(r, off + i - 1) = w(t - i);
    for (int j = 1; j <= q; j++) X(r, off + p + j - 1) = ehat(t - j);
  }
  return minimosCuadrados(X, w.tail(filas), beta);
}

/*
 * raicesDentro
 * ------------
 * Para el polinomio 1 + s*a1 z + ... + s*am z^m (a = beta(inicio..inicio+m-1)),
 * verifica que sus raíces estén FUERA del círculo unitario: los autovalores de
 * la matriz compañera (raíces inversas) deben tener módulo < LIMITE_RAIZ.
 *
 *          | -s*a1 -s*a2 ... -s*am |
 *     C =  |   1     0   ...   0   |
 *          |   0     1   ...   0   |
 *
 *   AR: 1 - phi1 z - ...   -> s = -1      MA: 1 + theta1 z + ... -> s = +1
 */
bool raicesDentro(const VectorXd& beta, int inicio, int m, double s) {
  if (m == 0) return true;
  if (m == 1) return fabs(beta(inicio)) < LIMITE_RAIZ;

  MatrixXd C = MatrixXd::Zero(m, m);
  for (int j = 0; j < m; j++) C(0, j) = -s * beta(inicio + j);
  for (int i = 1; i < m; i++) C(i, i - 1) = 1.0;

  Eigen::EigenSolver<MatrixXd> es(C, false);      // false: solo autovalores
  if (es.info() != Eigen::Success) return false;
  return (es.eigenvalues().array().abs() < LIMITE_RAIZ).all();
}

// Parte AR estacionaria y parte MA invertible
bool esValido(const VectorXd& beta, int p, int q, bool cte) {
  const int off = cte ? 1 : 0;
  return raicesDentro(beta, off, p, -1.0) && raicesDentro(beta, off + p, q, +1.0);
}

/*
 * refinarCSS_LM  (OPTIMIZACIÓN NO LINEAL)
 * ---------------------------------------
 *   (J'J + lambda * diag(J'J)) * paso = -J'e
 * Se acepta el paso si reduce el SSE y el modelo sigue estacionario e
 * invertible (lambda /= 10); si no, lambda *= 10.
 * Devuelve el número de iteraciones usadas (-1 si no se pudo iniciar).
 */
int refinarCSS_LM(const VectorXd& w, int p, int q, bool cte, int t0, VectorXd& beta) {
  if (beta.size() == 0) return -1;
  VectorXd e, eN;
  MatrixXd J, JN;
  double sse = residualesCSS(w, p, q, cte, beta, t0, e, &J);
  if (!isfinite(sse)) return -1;

  double lambda = 1e-3;
  int k = 0;
  for (; k < LM_MAX_ITER; k++) {
    MatrixXd M = J.transpose() * J;
    M.diagonal() *= (1.0 + lambda);
    VectorXd paso  = M.ldlt().solve(-J.transpose() * e);
    VectorXd betaN = beta + paso;

    double sseN = residualesCSS(w, p, q, cte, betaN, t0, eN, &JN);
    if (isfinite(sseN) && sseN < sse && esValido(betaN, p, q, cte)) {
      const double mejora = (sse - sseN) / sse;
      beta = betaN; e = eN; J = JN; sse = sseN;        // paso aceptado
      lambda = fmax(lambda / 10.0, 1e-12);
      if (mejora < LM_TOL_REL) { k++; break; }
    } else {
      lambda *= 10.0;                                  // paso rechazado
      if (lambda > 1e10) { k++; break; }
    }
    yield();
  }
  return k;
}

// ============================================================
// MODELO ARIMA(p,d,q) DE UNA VARIABLE (temperatura o humedad)
// ============================================================

struct ModeloARIMA {
  const char* nombre;
  const char* letra;     // "T" / "H"
  const char* unidad;
  float lo, hi;          // límites físicos del pronóstico

  Serie serie;           // niveles X(t)

  // Modelo seleccionado
  bool   ok = false;
  int    p = 0, q = 0;
  bool   cte = false;                 // con constante (d = 1: con deriva)
  double c = 0, muW = NAN, sigma2 = NAN;   // muW = media de W = c / (1 - sum phi)
  double phi[P_MAX] = {0}, theta[Q_MAX] = {0};
  int    nAjuste = 0, nEf = 0;
  Metricas ajuste;                                 // residuales CSS en la ventana
  // Tabla de selección por [opción de constante][p][q]:
  //   sseHR  : SSE con los valores iniciales de Hannan-Rissanen
  //   sseOpt : SSE después de Levenberg-Marquardt
  //   iterLM : iteraciones usadas (-1 = no se refinó)
  double aic[2][P_MAX + 1][Q_MAX + 1], bic[2][P_MAX + 1][Q_MAX + 1];
  double sseHR[2][P_MAX + 1][Q_MAX + 1], sseOpt[2][P_MAX + 1][Q_MAX + 1];
  int    iterLM[2][P_MAX + 1][Q_MAX + 1];
  int    pBIC = -1, qBIC = -1, cBIC = -1;          // mejor modelo según BIC

  // Innovaciones recientes: eps[0] = e(t), eps[1] = e(t-1), ...
  double eps[Q_MAX] = {0};

  // Evaluación fuera de muestra a 1 paso
  float    predSig  = NAN;
  float    predEval = NAN;
  Metricas unPaso;

  // Historia corta para la gráfica
  float histReal[GRAF_HIST];
  float histPred[GRAF_HIST];
  int   histHead = 0, histCount = 0;

  ModeloARIMA(const char* n, const char* l, const char* u, float lo_, float hi_)
    : nombre(n), letra(l), unidad(u), lo(lo_), hi(hi_) {
    limpiarTabla();
  }

  void limpiarTabla() {
    for (int o = 0; o < 2; o++)
      for (int a = 0; a <= P_MAX; a++)
        for (int b = 0; b <= Q_MAX; b++) {
          aic[o][a][b] = bic[o][a][b] = sseHR[o][a][b] = sseOpt[o][a][b] = NAN;
          iterLM[o][a][b] = -1;
        }
  }

  /*
   * difAt(k, i) = (1-B)^k X en el instante t-i  (i = 0 -> más reciente)
   *   = sum_{j=0..k} (-1)^j C(k,j) X(t-i-j).  NAN si faltan valores.
   */
  double difAt(int k, int i) const {
    if (i + k >= serie.count) return NAN;
    double s = 0, b = 1;                           // b = C(k, j)
    for (int j = 0; j <= k; j++) {
      s += ((j & 1) ? -b : b) * serie.get(serie.count - 1 - i - j);
      b = b * (k - j) / (j + 1);
    }
    return s;
  }

  /*
   * pronosticarCrudo
   * ----------------
   * Pronósticos X(t+1..t+H) sin recortar (out[h-1] = X(t+h)):
   *   1. W(t+h) = [c] + sum_i phi_i W(t+h-i) + sum_{j=h..q} theta_j e(t+h-j)
   *   2. Integración: niv[k] = (1-B)^k X; para k = d-1..0: niv[k] += niv[k+1]
   * Devuelve false si no hay modelo o faltan valores.
   */
  bool pronosticarCrudo(int H, double* out) const {
    if (!ok || H < 1 || H > H_MAX) return false;
    double W[P_MAX + H_MAX];                       // W[P_MAX-1-i] = W(t-i); W[P_MAX+h-1] = W(t+h)
    for (int i = 0; i < p; i++) {
      W[P_MAX - 1 - i] = difAt(D_ORD, i);
      if (isnan(W[P_MAX - 1 - i])) return false;
    }
    double niv[3];                                 // niv[k] = (1-B)^k X(t), k < d
    for (int k = 0; k < D_ORD; k++) {
      niv[k] = difAt(k, 0);
      if (isnan(niv[k])) return false;
    }
    for (int h = 1; h <= H; h++) {
      double v = cte ? c : 0.0;
      for (int i = 1; i <= p; i++) v += phi[i - 1] * W[P_MAX + h - 1 - i];
      for (int j = h; j <= q; j++) v += theta[j - 1] * eps[j - h];
      W[P_MAX + h - 1] = v;
      for (int k = D_ORD - 1; k >= 0; k--) { niv[k] += v; v = niv[k]; }   // integra d veces
      out[h - 1] = v;
    }
    return true;
  }

  float recortar(double v) const {
    float f = (float)v;
    if (f < lo) f = lo;
    if (f > hi) f = hi;
    return f;
  }

  // Pronósticos recortados a los límites físicos (NAN si no hay modelo)
  void pronosticos(int H, float* out) const {
    double crudo[H_MAX];
    bool hay = pronosticarCrudo(H, crudo);
    for (int h = 0; h < H; h++) out[h] = hay ? recortar(crudo[h]) : NAN;
  }
  float pronostico(int h) const {
    double crudo[H_MAX];
    if (!pronosticarCrudo(h, crudo)) return NAN;
    return recortar(crudo[h - 1]);
  }

  float histRealAt(int i) const { return histReal[(histHead - histCount + i + 2 * GRAF_HIST) % GRAF_HIST]; }
  float histPredAt(int i) const { return histPred[(histHead - histCount + i + 2 * GRAF_HIST) % GRAF_HIST]; }

  void actualizar(float x, bool evaluar) {
    predEval = evaluar ? predSig : NAN;
    if (!isnan(predEval)) unPaso.agregar(x, predEval);

    histReal[histHead] = x;
    histPred[histHead] = predEval;
    histHead = (histHead + 1) % GRAF_HIST;
    if (histCount < GRAF_HIST) histCount++;

    // Pronóstico crudo X_hat(t|t-1), antes de agregar la nueva lectura
    double pc = NAN;
    if (ok) { double o; if (pronosticarCrudo(1, &o)) pc = o; }

    serie.push(x);

    // Nueva innovación. Como X_hat(t|t-1) = X(t-1) + W_hat(t|t-1) (d = 1),
    // e(t) = X(t) - X_hat(t|t-1) = W(t) - W_hat(t|t-1).  (0 si no hubo pronóstico)
    if (ok && q > 0) {
      double e = isnan(pc) ? 0.0 : (double)x - pc;
      if (!isfinite(e) || fabs(e) > 1e3) {          // recursión inestable: se reinicia
        memset(eps, 0, sizeof(eps));
      } else {
        for (int i = Q_MAX - 1; i > 0; i--) eps[i] = eps[i - 1];
        eps[0] = e;
      }
    }
    predSig = pronostico(1);
  }

  void reiniciar() {           // hueco largo: se conservan los parámetros
    serie.limpiar();
    histHead = histCount = 0;
    memset(eps, 0, sizeof(eps));
    predSig = predEval = NAN;
  }

  // Ajusta ARIMA(p,D_ORD,q) en la rejilla (con / sin constante) y elige por AIC
  void ajustar() {
    const int n = serie.count;
    if (n < N_MIN_AJUSTE) return;

    // Copia la ventana a Eigen y diferencia d veces: W = (1-B)^d X
    VectorXd x(n);
    for (int i = 0; i < n; i++) x(i) = serie.get(i);
    VectorXd w = x;
    for (int k = 0; k < D_ORD; k++) {
      const int L = w.size();
      VectorXd dw = w.tail(L - 1) - w.head(L - 1);
      w = dw;
    }
    const int nw = w.size();                       // = n - d;  w(tw) corresponde a x(tw + d)
    const double media = w.mean();
    const int t0 = P_MAX;                          // condicionamiento común
    const int ne = nw - t0;                        // n efectivo del SSE condicional

    // Hannan-Rissanen paso 1: innovaciones estimadas con un AR(m) largo
    const int m = (nw > 10 * M_AR_HR) ? M_AR_HR : 2;
    VectorXd ehat;
    const bool hrOk = residualesARLargo(w, m, ehat);

    limpiarTabla();
    int mejorP = -1, mejorQ = -1, mejorC = -1;
    VectorXd mejorBeta;
    double mejorSSE = INFINITY;
    pBIC = qBIC = cBIC = -1;

    for (int oc = 0; oc < 2; oc++) {
      if (!DERIVA_PERMITIDA[oc]) continue;
      const bool conC = (oc == 1);
      for (int pp = 0; pp <= P_MAX; pp++) {
        for (int qq = 0; qq <= Q_MAX; qq++) {
          if (ORDEN_FIJO && (pp != P_FIJO || qq != Q_FIJO)) continue;
          const int k = (conC ? 1 : 0) + pp + qq;

          // a) Valores iniciales (Hannan-Rissanen).
          VectorXd beta;
          bool inicialHR = (qq == 0 || hrOk) &&
                           valoresInicialesHR(w, ehat, m, pp, qq, conC, t0, beta);

          // b) Igual que statsmodels: si los valores iniciales no se pudieron
          //    calcular o no son estacionarios/invertibles, se arranca con
          //    phi = theta = 0 (siempre válido), c = media de W, y el
          //    optimizador se encarga del resto.
          if (!inicialHR || !esValido(beta, pp, qq, conC)) {
            Serial.printf("  ARIMA(%d,%d,%d)%s: inicio HR no valido -> phi = theta = 0. HR:",
                          pp, D_ORD, qq, conC ? "+c" : "");
            for (int j = (conC ? 1 : 0); j < k && inicialHR; j++) Serial.printf(" %.3f", beta(j));
            Serial.println();
            inicialHR = false;
            beta = VectorXd::Zero(k);
            if (conC) beta(0) = media;
          }

          VectorXd e;
          sseHR[oc][pp][qq] = residualesCSS(w, pp, qq, conC, beta, t0, e, nullptr);

          // c) Optimización no lineal (innecesaria si q = 0 y la regresión fue válida)
          if (USAR_REFINAMIENTO_LM && k > 0 && isfinite(sseHR[oc][pp][qq]) && (qq > 0 || !inicialHR))
            iterLM[oc][pp][qq] = refinarCSS_LM(w, pp, qq, conC, t0, beta);

          const double sse = residualesCSS(w, pp, qq, conC, beta, t0, e, nullptr);
          sseOpt[oc][pp][qq] = sse;

          if (isfinite(sse) && sse > 0) {
            const double s2   = sse / ne;
            const double logL = -0.5 * ne * (log(2.0 * M_PI * s2) + 1.0);
            const int    kPar = k + 1;               // [c], phis, thetas y sigma2
            aic[oc][pp][qq] = -2.0 * logL + 2.0 * kPar;
            bic[oc][pp][qq] = -2.0 * logL + kPar * log((double)ne);
            if (mejorP < 0 || aic[oc][pp][qq] < aic[mejorC][mejorP][mejorQ]) {
              mejorC = oc; mejorP = pp; mejorQ = qq; mejorBeta = beta; mejorSSE = sse;
            }
            if (pBIC < 0 || bic[oc][pp][qq] < bic[cBIC][pBIC][qBIC]) { cBIC = oc; pBIC = pp; qBIC = qq; }
          } else {
            Serial.printf("  ARIMA(%d,%d,%d)%s: descartado (SSE invalido: %.4f)\n",
                          pp, D_ORD, qq, conC ? "+c" : "", sse);
          }
          yield();
        }
      }
    }
    if (mejorP < 0) return;

    // Guarda el modelo elegido
    ok  = true;
    cte = (mejorC == 1);
    p   = mejorP;
    q   = mejorQ;
    const int off = cte ? 1 : 0;
    c = cte ? mejorBeta(0) : 0.0;
    double sumPhi = 0;
    for (int i = 0; i < P_MAX; i++) { phi[i] = (i < p) ? mejorBeta(off + i) : 0.0; sumPhi += phi[i]; }
    for (int j = 0; j < Q_MAX; j++) theta[j] = (j < q) ? mejorBeta(off + p + j) : 0.0;
    muW     = cte ? c / (1.0 - sumPhi) : 0.0;     // d=0: media; d=1: deriva por paso
    nAjuste = n;
    nEf     = ne;
    sigma2  = mejorSSE / ne;

    // Residuales del modelo elegido: métricas de ajuste (en la escala de X)
    // e innovaciones actuales. El error a 1 paso en X es el mismo que en W.
    VectorXd e;
    residualesCSS(w, p, q, cte, mejorBeta, t0, e, nullptr);
    ajuste.limpiar();
    for (int tw = t0; tw < nw; tw++) {
      const double real = x(tw + D_ORD);
      ajuste.agregar(real, real - e(tw));          // pred = X - e
    }
    for (int j = 0; j < Q_MAX; j++) eps[j] = (j < q) ? e(nw - 1 - j) : 0.0;   // eps[0] = e(t)
    predSig = pronostico(1);
  }
};

ModeloARIMA arT("Temperatura", "T", "C", -INFINITY, INFINITY);
ModeloARIMA arH("Humedad", "H", "%", 0.0f, 100.0f);

uint32_t ultimaMuestraAbs = 0;   // nº de intervalo (desde 2000-01-01) de la última muestra
bool     hayMuestra = false;
int      muestrasDesdeAjuste = 0;
unsigned long duracionAjusteMs = 0;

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
  arT.actualizar(t, true);
  arH.actualizar(h, true);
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
    display.print("Estimando ARIMA...");
    display.display();
  }
  unsigned long t0 = millis();
  arT.ajustar();
  arH.ajustar();
  duracionAjusteMs = millis() - t0;
  muestrasDesdeAjuste = 0;
  Serial.printf("-> ARIMA re-estimado (HR%s) en %lu ms: T ARIMA(%d,%d,%d)%s, H ARIMA(%d,%d,%d)%s\n",
                USAR_REFINAMIENTO_LM ? " + LM" : "", duracionAjusteMs,
                arT.p, D_ORD, arT.q, arT.cte ? "+c" : "",
                arH.p, D_ORD, arH.q, arH.cte ? "+c" : "");
}

/*
 * precargarDesdeSD
 * ----------------
 * Lee el final de /datos_clima.csv y vuelve a pasar los últimos ~N registros
 * por registrarMuestra(). Acepta los dos formatos usados por los sketches:
 *   Fecha,Hora,T,H                                     (sketch base)
 *   Fecha,Hora,T_orig,H_orig,T_corr,H_corr[,pred...]   (sketches GM / MA / este)
 */
void precargarDesdeSD() {
  File f = SD.open("/datos_clima.csv", FILE_READ);
  if (!f) return;

  const size_t BYTES_POR_LINEA = 80;   // estimación holgada
  size_t tam = f.size();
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
// 0 = principal; 1..4 = temperatura; 5..8 = humedad
#define SUBPANTALLAS   4       // modelo, errores, gráfica, tabla AIC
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
  if (arT.ok && arH.ok) display.printf("ARIMA T:%.1fC H:%.0f%%", arT.predSig, arH.predSig);
  else {
    char f[12];
    fmtFaltan(f, sizeof(f), arT.serie.count);
    display.printf("ARIMA: faltan %s", f);
  }

  display.setCursor(0, 54);
  display.print(sdOK ? "SD:OK" : "SD:ERR");
  display.print("  [BTN] ARIMA");
}

void dibujarModelo(const ModeloARIMA& m) {
  char s[16];
  display.setTextSize(1);
  display.setCursor(0, 0);
  if (!m.ok) {
    display.printf("ARIMA %s\n\n", m.nombre);
    char f[12];
    fmtFaltan(f, sizeof(f), m.serie.count);
    display.printf("Ciclo de 24h: faltan\n%s\n", f);
    display.printf("\nHist: %d/%d", m.serie.count, N_VALORES);
    return;
  }
  display.printf("ARIMA(%d,%d,%d) %s\n", m.p, D_ORD, m.q, m.letra);
  if (!m.cte)          display.print("sin constante\n");
  else if (D_ORD == 0) display.printf("mu=%.3f c=%.4f\n", m.muW, m.c);
  else                 display.printf("deriva=%.5f/paso\n", m.muW);

  // phis (f) y thetas (t) en dos columnas, 3 renglones (p + q <= 6)
  char etq[P_MAX + Q_MAX];
  int  idx[P_MAX + Q_MAX];
  double val[P_MAX + Q_MAX];
  int nc = 0;
  for (int i = 0; i < m.p; i++) { etq[nc] = 'f'; idx[nc] = i + 1; val[nc] = m.phi[i];   nc++; }
  for (int j = 0; j < m.q; j++) { etq[nc] = 't'; idx[nc] = j + 1; val[nc] = m.theta[j]; nc++; }
  if (nc == 0) display.print(D_ORD == 1 ? "(caminata aleatoria)" : "(sin phis ni thetas)");
  for (int k = 0; k < nc && k < 6; k++) {
    display.setCursor((k % 2) * 60, 16 + (k / 2) * 8);
    display.printf("%c%d=%6.3f", etq[k], idx[k], val[k]);
  }

  display.setCursor(0, 40);
  display.printf("s2=%.5f AIC=%.0f\n", m.sigma2, m.aic[m.cte ? 1 : 0][m.p][m.q]);
  fmt(s, sizeof(s), m.predSig, 2);
  display.printf("Pred +%dm: %s %s\n", INTERVALO_MIN, s, m.unidad);
  display.printf("Reajuste en %d min", max(0, REAJUSTE_MUESTRAS - muestrasDesdeAjuste) * INTERVALO_MIN);
}

void dibujarErrores(const ModeloARIMA& m) {
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.printf("ARIMA(%d,%d,%d) %s err.\n", m.p, D_ORD, m.q, m.letra);
  display.println("       Ajuste  1 paso");
  bool a = m.ok;
  filaTabla("MAE",   a ? m.ajuste.mae()  : NAN, m.unPaso.mae(),  4);
  filaTabla("RMSE",  a ? m.ajuste.rmse() : NAN, m.unPaso.rmse(), 4);
  filaTabla("MAPE%", a ? m.ajuste.mape() : NAN, m.unPaso.mape(), 3);
  filaTabla("R2",    a ? m.ajuste.r2()   : NAN, m.unPaso.r2(),   4);
  display.printf("%-5s%8lu%8lu\n", "n", a ? (unsigned long)m.ajuste.n : 0UL, (unsigned long)m.unPaso.n);
  display.print("Ajuste=ventana N");
}

void dibujarGrafica(const ModeloARIMA& m) {
  const int Y0 = 10, Y1 = SCREEN_HEIGHT - 1;
  const int nh = m.histCount;

  float fut[GRAF_FUT];
  m.pronosticos(GRAF_FUT, fut);                  // fut[h-1] = X(t+h)

  // Escala vertical automática
  float mn = INFINITY, mx = -INFINITY;
  auto incluir = [&](float y) { if (!isnan(y) && !isinf(y)) { if (y < mn) mn = y; if (y > mx) mx = y; } };
  for (int i = 0; i < nh; i++) { incluir(m.histRealAt(i)); incluir(m.histPredAt(i)); }
  for (int h = 0; h < GRAF_FUT; h++) incluir(fut[h]);

  display.setTextSize(1);
  display.setCursor(0, 0);
  if (isinf(mn)) { display.printf("ARIMA %s sin datos", m.letra); return; }
  display.printf("%d%d%d %s %.1f-%.1f%s", m.p, D_ORD, m.q, m.letra, mn, mx, m.unidad);
  if (mx - mn < 0.5f) { float cc = 0.5f * (mx + mn); mn = cc - 0.25f; mx = cc + 0.25f; }

  auto mapY = [&](float y) -> int { return Y1 - (int)lroundf((y - mn) / (mx - mn) * (Y1 - Y0)); };

  // Línea vertical punteada = "ahora"
  for (int y = Y0; y <= Y1; y += 3) display.drawPixel(GRAF_HIST - 1, y, SSD1306_WHITE);

  // Con d = 0 el proceso tiene media: línea punteada horizontal
  if (D_ORD == 0 && m.ok && m.cte && isfinite(m.muW) && m.muW >= mn && m.muW <= mx)
    for (int x = GRAF_HIST; x < SCREEN_WIDTH; x += 4) display.drawPixel(x, mapY((float)m.muW), SSD1306_WHITE);

  // Historia: real (línea) y predicción a 1 paso (puntos)
  int x0 = GRAF_HIST - nh;
  for (int i = 0; i < nh; i++) {
    if (i > 0)
      display.drawLine(x0 + i - 1, mapY(m.histRealAt(i - 1)), x0 + i, mapY(m.histRealAt(i)), SSD1306_WHITE);
    float pr = m.histPredAt(i);
    if (!isnan(pr) && (i % 2 == 0)) display.drawPixel(x0 + i, mapY(pr), SSD1306_WHITE);
  }

  // Pronóstico futuro (integrado): nivel estable o pendiente de la deriva
  float prev = (nh > 0) ? m.histRealAt(nh - 1) : NAN;
  for (int h = 1; h <= GRAF_FUT; h++) {
    float v = fut[h - 1];
    if (!isnan(prev) && !isnan(v))
      display.drawLine(GRAF_HIST - 2 + h, mapY(prev), GRAF_HIST - 1 + h, mapY(v), SSD1306_WHITE);
    prev = v;
  }
}

// Celda de la tabla de AIC: diferencia con el mínimo (dAIC), 4 caracteres
void fmtDeltaAIC(char* out, size_t len, double a, double amin) {
  if (!isfinite(a) || !isfinite(amin)) { snprintf(out, len, "--"); return; }
  double d = a - amin;
  if (d >= 999.5)    snprintf(out, len, "999+");
  else if (d < 9.95) snprintf(out, len, "%.1f", d);
  else               snprintf(out, len, "%.0f", d);
}

// Tabla de selección: dAIC por (p, q) para la opción de constante elegida
// (como el mapa de calor del cuaderno); * = modelo elegido.
void dibujarTablaAIC(const ModeloARIMA& m) {
  const int oSel = m.cte ? 1 : 0;
  double amin = INFINITY, aminOtra = INFINITY;
  for (int o = 0; o < 2; o++)
    for (int a = 0; a <= P_MAX; a++)
      for (int b = 0; b <= Q_MAX; b++) {
        double v = m.aic[o][a][b];
        if (!isfinite(v)) continue;
        if (v < amin) amin = v;
        if (o != oSel && v < aminOtra) aminOtra = v;
      }

  display.setTextSize(1);
  display.setCursor(0, 0);
  display.printf("%s d=%d %s dAIC\n", m.letra, D_ORD,
                 (D_ORD == 1) ? (m.cte ? "c/deriva" : "s/deriva") : (m.cte ? "c/const" : "s/const"));
  display.print("p");
  for (int b = 0; b <= Q_MAX; b++) display.printf("%5d", b);
  display.print("\n");
  for (int a = 0; a <= P_MAX; a++) {
    display.printf("%d", a);
    for (int b = 0; b <= Q_MAX; b++) {
      char s[8];
      fmtDeltaAIC(s, sizeof(s), m.aic[oSel][a][b], amin);
      display.printf("%c%4s", (m.ok && a == m.p && b == m.q) ? '*' : ' ', s);
    }
    display.print("\n");
  }
  display.setCursor(0, 48);
  if (isfinite(aminOtra)) {
    char s[8];
    fmtDeltaAIC(s, sizeof(s), aminOtra, amin);
    display.printf("%s: dAIC %s\n", (D_ORD == 1) ? (m.cte ? "s/deriva" : "c/deriva") : "otra", s);
  } else if (isfinite(amin)) {
    display.printf("AIC min = %.1f\n", amin);
  }
  if (m.pBIC >= 0) display.printf("BIC: (%d,%d,%d)%s", m.pBIC, D_ORD, m.qBIC, m.cBIC == 1 ? "+c" : "");
}

void dibujarPantalla(const RtcDateTime& now, float temperatura, float humedad) {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  if (pantalla == 0) {
    dibujarPrincipal(now, temperatura, humedad);
  } else {
    const ModeloARIMA& m = ((pantalla - 1) / SUBPANTALLAS == 0) ? arT : arH;
    switch ((pantalla - 1) % SUBPANTALLAS) {
      case 0: dibujarModelo(m);   break;
      case 1: dibujarErrores(m);  break;
      case 2: dibujarGrafica(m);  break;
      case 3: dibujarTablaAIC(m); break;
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
void imprimirBloque(const ModeloARIMA& m) {
  Serial.printf("--- %s (real = %.2f %s) ---\n", m.nombre, m.serie.ultimo(), m.unidad);
  if (!m.ok) { Serial.printf("Modelo no estimado (hist %d/%d)\n", m.serie.count, N_MIN_AJUSTE); return; }
  Serial.printf("Modelo ARIMA(%d,%d,%d) %s ajustado con n=%d, n_ef=%d  (reajuste en %d min)\n",
                m.p, D_ORD, m.q, m.cte ? (D_ORD == 1 ? "con deriva" : "con constante") : "sin constante",
                m.nAjuste, m.nEf, max(0, REAJUSTE_MUESTRAS - muestrasDesdeAjuste) * INTERVALO_MIN);
  if (m.cte) {
    if (D_ORD == 0) Serial.printf("const (mu)       = %.6f\n", m.muW);
    else            Serial.printf("deriva (x1)      = %.6f por paso\n", m.muW);
    Serial.printf("intercepto c     = %.6f\n", m.c);
  }
  for (int i = 0; i < m.p; i++) Serial.printf("ar.L%d            = %.6f\n", i + 1, m.phi[i]);
  for (int j = 0; j < m.q; j++) Serial.printf("ma.L%d            = %.6f\n", j + 1, m.theta[j]);
  Serial.printf("sigma2           = %.6f\n", m.sigma2);
  Serial.printf("Estimador: %s\n", USAR_REFINAMIENTO_LM ? "Hannan-Rissanen + CSS/Levenberg-Marquardt"
                                                       : "Hannan-Rissanen");
  Serial.println("  c p q          AIC          BIC       SSE_HR      SSE_opt  iter");
  for (int o = 0; o < 2; o++) {
    if (!DERIVA_PERMITIDA[o]) continue;
    for (int a = 0; a <= P_MAX; a++)
      for (int b = 0; b <= Q_MAX; b++) {
        if (ORDEN_FIJO && (a != P_FIJO || b != Q_FIJO)) continue;
        const bool sel = (o == (m.cte ? 1 : 0) && a == m.p && b == m.q);
        const bool selBIC = (o == m.cBIC && a == m.pBIC && b == m.qBIC);
        Serial.printf("  %d %d %d %12.3f %12.3f %12.6f %12.6f %5d%s\n", o, a, b,
                      m.aic[o][a][b], m.bic[o][a][b], m.sseHR[o][a][b], m.sseOpt[o][a][b],
                      m.iterLM[o][a][b], sel ? "  <- AIC" : (selBIC ? "  <- BIC" : ""));
      }
  }
  Serial.printf("Ajuste   RMSE=%.6f MAE=%.6f R2=%.6f\n", m.ajuste.rmse(), m.ajuste.mae(), m.ajuste.r2());
  Serial.printf("1 paso   pred usada=%.4f  RMSE=%.6f MAE=%.6f MAPE=%.4f%% R2=%.6f n=%lu\n",
                m.predEval, m.unPaso.rmse(), m.unPaso.mae(), m.unPaso.mape(), m.unPaso.r2(),
                (unsigned long)m.unPaso.n);
  float fut[H_MAX];
  m.pronosticos(H_MAX, fut);
  Serial.print("Pronostico:");
  for (size_t k = 0; k < N_HORIZONTES; k++)
    if (HORIZONTES[k] <= H_MAX)
      Serial.printf("  +%dmin=%.3f", HORIZONTES[k] * INTERVALO_MIN, fut[HORIZONTES[k] - 1]);
  Serial.println();
}

void imprimirMetricas(const RtcDateTime& t) {
  Serial.println("=======================================================");
  Serial.printf("ARIMA(p,%d,q) | %02d/%02d/%04d %02d:%02d | cada %d min | hist %d/%d\n", D_ORD,
                t.Day(), t.Month(), t.Year(), t.Hour(), t.Minute(), INTERVALO_MIN, arT.serie.count, N_VALORES);
  imprimirBloque(arT);
  imprimirBloque(arH);
  Serial.println("=======================================================");
}

void guardarSD(const RtcDateTime& now, float refT, float refH, float t, float h) {
  if (!sdOK) return;

  // Mismo formato que los otros sketches; el pronóstico guardado es el que
  // el ARIMA hizo para ESTA muestra.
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

  // Pronósticos y orden del modelo en cada muestra
  // (c_X = 1 si lleva constante/deriva; muW_X = media de W: deriva por paso si d = 1)
  f = SD.open("/modelo_arima.csv", FILE_APPEND);
  if (f) {
    if (f.size() == 0) f.println("Fecha,Hora,T,H,T_pred,H_pred,p_T,d_T,q_T,c_T,muW_T,p_H,d_H,q_H,c_H,muW_H");
    f.printf("%02d/%02d/%04d,%02d:%02d:%02d,%.2f,%.2f,",
             now.Day(), now.Month(), now.Year(), now.Hour(), now.Minute(), now.Second(), t, h);
    if (isnan(arT.predEval)) f.print(","); else f.printf("%.4f,", arT.predEval);
    if (isnan(arH.predEval)) f.print(","); else f.printf("%.4f,", arH.predEval);
    if (arT.ok) f.printf("%d,%d,%d,%d,%.6f,", arT.p, D_ORD, arT.q, arT.cte ? 1 : 0, arT.muW);
    else f.print(",,,,,");
    if (arH.ok) f.printf("%d,%d,%d,%d,%.6f\n", arH.p, D_ORD, arH.q, arH.cte ? 1 : 0, arH.muW);
    else f.print(",,,,\n");
    f.close();
  }
}

// ============================================================
// SETUP
// ============================================================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BOTON, INPUT_PULLUP);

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

  // -- PRECARGA DE LOS ÚLTIMOS N VALORES DESDE LA SD Y PRIMER AJUSTE --
  if (PRECARGAR_SD && sdOK) {
    if (ENABLE_SCREEN) { display.println("Precargando SD..."); display.display(); }
    precargarDesdeSD();
    if (necesitaAjuste()) ajustarModelos();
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
      if (arT.ok && arH.ok) Serial.printf("ARIMA T: %.1f C  H: %.0f %% | ", arT.predSig, arH.predSig);
      Serial.println(sdOK ? "SD: OK" : "SD: ERROR");
    }

    // ==========================================
    // UNA MUESTRA CADA INTERVALO_MIN MINUTOS: ARIMA(p,d,q) y SD
    // ==========================================
    if (now.IsValid() && !isnan(temperatura) && !isnan(humedad)) {
      uint32_t muestraAbs = now.TotalSeconds() / (60UL * INTERVALO_MIN);
      // 0. Evalúa la predicción hecha para esta muestra, actualiza la
      //    innovación e(t) y calcula el pronóstico siguiente. Devuelve false
      //    si el intervalo ya estaba registrado (p. ej. por la precarga).
      if (registrarMuestra(muestraAbs, temperatura, humedad)) {

        // 1. SD primero (no espera a la re-estimación)
        Serial.printf(">>> TX: %02d/%02d/%04d,%02d:%02d:%02d,%.1f,%.0f\n",
                      now.Day(), now.Month(), now.Year(),
                      now.Hour(), now.Minute(), now.Second(), temperatura, humedad);

        // guardarSD(now, ref_temperatura, ref_humedad, temperatura, humedad);

        // 2. Re-estimación periódica del modelo
        if (necesitaAjuste()) ajustarModelos();
        imprimirMetricas(now);
      }
    }
  }

  if (ENABLE_SCREEN && redibujar) {
    redibujar = false;
    dibujarPantalla(now, temperatura, humedad);
  }

  delay(10);
}

SET_LOOP_TASK_STACK_SIZE(16 * 1024);