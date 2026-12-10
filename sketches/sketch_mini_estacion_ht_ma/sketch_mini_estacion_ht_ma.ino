/*
 * MINI ESTACIÓN T/H - MODELO DE MEDIAS MÓVILES MA(q)
 * ==================================================
 * Implementación en ESP32 DevKit del cuaderno modelo_MA:
 *
 *    X(t) = mu + e(t) + theta1 e(t-1) + ... + thetaq e(t-q)
 *
 *   1. Se toma una muestra cada INTERVALO_MIN = 5 minutos y se guardan en
 *      memoria los últimos N valores (288 = 24 h).
 *   2. Se ajustan los modelos MA(0) ... MA(Q_MAX) y se elige el orden q con
 *      menor AIC (igual que el cuaderno, Q_MAX = 5).
 *   3. Estimación: el cuaderno usa ARIMA de statsmodels (máxima verosimilitud).
 *      En el ESP32 se usa Hannan-Rissanen + refinamiento CSS no lineal:
 *        a) Valores iniciales (Hannan-Rissanen, dos regresiones lineales):
 *             - Se ajusta un AR(m) largo por mínimos cuadrados; sus residuales
 *               estiman las innovaciones e(t).
 *             - Se regresa X(t) sobre [1, e(t-1) ... e(t-q)] -> mu, theta1..thetaq.
 *        b) Se verifica que el modelo sea invertible (raíces del polinomio MA
 *           fuera del círculo unitario, con la matriz compañera).
 *        c) Optimización no lineal: partiendo de (a) se minimiza
 *              SSE = sum e(t)^2,   e(t) = X(t) - mu - sum theta_i e(t-i)
 *           con Levenberg-Marquardt (jacobiano analítico de la recursión CSS).
 *           Equivale a maximizar la verosimilitud gaussiana CONDICIONAL; con
 *           n = 288 queda muy cerca de la MLE exacta de statsmodels.
 *      Con el SSE final: AIC = -2 logL + 2k,  BIC = -2 logL + k ln(n),  k = q + 2.
 *      El álgebra lineal usa Eigen.
 *   4. Predicción (cuaderno, sección 8):
 *        X(t+h) = mu + sum_{i=h..q} theta_i e(t+h-i)     para h <= q
 *        X(t+h) = mu                                     para h >  q
 *      -> la memoria del MA(q) es de solo q pasos; luego vuelve a la media.
 *   5. Métricas de AJUSTE (residuales CSS en la ventana) y FUERA DE MUESTRA a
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
 *
 * CAPTURA DE PANTALLA (pulsador en PIN_CAPTURA contra GND):
 *   Guarda lo que muestra la OLED en ese momento como /cap_AAAAMMDD_HHMMSS.bmp
 *   en la SD (y en formato PBM por Serial si CAPTURA_SERIAL = true).
 *   La pantalla se invierte un instante para confirmar (3 veces si falló la SD).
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
// #include <Arduino.h>
// SET_LOOP_TASK_STACK_SIZE(16 * 1024);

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

// --- 5b. CAPTURA DE PANTALLA ---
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

// --- 6. PARÁMETROS DEL MODELO ---
// INTERVALO_MIN : minutos entre muestras del modelo (el sensor se sigue leyendo
//                 cada 500 ms para la pantalla, pero al modelo y a la SD
//                 solo entra una muestra cada INTERVALO_MIN minutos,
//                 alineada al reloj: hh:00, hh:05, hh:10, ...).
#define INTERVALO_MIN    5
#define MUESTRAS_DIA     (24 * 60 / INTERVALO_MIN)     // 288 muestras = 24 h
// N_VALORES     : valores en memoria por variable = ventana de ajuste (24 h).
// N_MIN_AJUSTE  : valores mínimos para el primer ajuste. Se espera un ciclo
//                 completo de 24 h (288 muestras) antes de estimar el modelo y
//                 empezar a pronosticar el siguiente ciclo.
// REAJUSTE_MUESTRAS: cada cuántas muestras se re-estima el modelo (12 = 1 h).
// Q_MAX         : orden máximo evaluado (cuaderno: 5).
// M_AR_HR       : orden del AR largo de Hannan-Rissanen (paso 1).
// MAX_HUECO_MUESTRAS: huecos <= este número de muestras se rellenan con el
//                 último valor; si son mayores se reinicia la serie.
#define N_VALORES          MUESTRAS_DIA
#define N_MIN_AJUSTE       MUESTRAS_DIA                // 288 muestras = 24 h
#define REAJUSTE_MUESTRAS  12
#define Q_MAX              5
#define M_AR_HR            10
#define MAX_HUECO_MUESTRAS 3                           // 15 min
#define PRECARGAR_SD       true
// REINICIAR_EN_HUECO: true  -> un hueco largo (o reloj hacia atrás) borra la serie.
//                     false -> se conserva la serie precargada de la SD y la
//                              muestra nueva se agrega a continuación.
#define REINICIAR_EN_HUECO false

// Optimización no lineal (refinamiento CSS con Levenberg-Marquardt)
// USAR_REFINAMIENTO_LM : false -> solo Hannan-Rissanen (comportamiento anterior).
// LM_MAX_ITER          : iteraciones máximas (suele converger en 5-8).
// LM_TOL_REL           : se detiene si la mejora relativa del SSE es menor.
// LIMITE_INVERTIBLE    : |raíz inversa| máxima aceptada (< 1 = invertible).
#define USAR_REFINAMIENTO_LM true
#define LM_MAX_ITER          20
#define LM_TOL_REL           1e-9
#define LIMITE_INVERTIBLE    0.995

// Gráficas (128 px de ancho = historia + pronóstico):
//   GRAF_FUT_MIN   : horizonte del pronóstico en minutos (60 = 12 pasos de 5 min).
//                    Ojo: el MA(q) regresa a mu después de q pasos (q <= Q_MAX = 5),
//                    así que después de q*5 min el pronóstico es una línea plana en mu.
//   GRAF_PX_PASO   : píxeles por paso del pronóstico (se "estira" para que se lea).
//   GRAF_HIST      : columnas (px) de historia = 128 - GRAF_FUT (80 con 60 min a 4 px).
//   GRAF_AGRUPAR   : mediciones que se compactan (promedian) en cada columna de
//                    la historia. Tiempo visible = GRAF_HIST * GRAF_AGRUPAR * INTERVALO_MIN:
//                      con GRAF_HIST = 80:  1 -> 6 h 40 min   2 -> 13 h 20 min   3 -> 20 h
//   GRAF_Z         : z del intervalo de predicción (0 = sin banda; 1.96 = 95 %).
#define GRAF_FUT_MIN    60
#define GRAF_FUT_PASOS  (GRAF_FUT_MIN / INTERVALO_MIN)           // 12 pasos
#define GRAF_PX_PASO    4
#define GRAF_FUT        (GRAF_FUT_PASOS * GRAF_PX_PASO)          // 48 px
#define GRAF_HIST       (SCREEN_WIDTH - GRAF_FUT)                // 80 px
#define GRAF_AGRUPAR    2
#define GRAF_HIST_MUESTRAS (GRAF_HIST * GRAF_AGRUPAR)             // búfer de la gráfica
#define GRAF_Z          0.0f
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
// ESTIMACIÓN MA(q)  (álgebra lineal con Eigen)
// ============================================================
// Convención usada en todas las funciones:
//   x    : la serie (vector de n valores, x(0) = más antiguo)
//   beta : parámetros del modelo = (mu, theta1, ..., thetaq)  -> tamaño q + 1
//   e    : innovaciones / residuales e(t), mismo tamaño que x

// Declaración adelantada: el IDE de Arduino genera los prototipos de las
// funciones justo antes de la primera función, que está antes de ModeloMA.
struct ModeloMA;

/*
 * minimosCuadrados
 * ----------------
 * beta que minimiza || X * beta - y ||^2, resuelto con QR (pivoteo de
 * columnas), que es numéricamente más estable que las ecuaciones normales.
 * Devuelve false si las columnas de X son linealmente dependientes.
 */
bool minimosCuadrados(const MatrixXd& X, const VectorXd& y, VectorXd& beta) {
  Eigen::ColPivHouseholderQR<MatrixXd> qr(X);
  if (qr.rank() < X.cols()) return false;
  beta = qr.solve(y);
  return true;
}

/*
 * residualesCSS
 * -------------
 * Recursión del modelo (Suma Condicional de Cuadrados):
 *     e(t) = x(t) - mu - sum_{i=1..q} theta_i * e(t-i),   con e(t) = 0 para t < 0
 * Llena el vector e y devuelve SSE = sum e(t)^2.
 * Devuelve INFINITY si la recursión explota (modelo no invertible).
 */
double residualesCSS(const VectorXd& x, const VectorXd& beta, VectorXd& e) {
  const int n = x.size();
  const int q = beta.size() - 1;
  e = VectorXd::Zero(n);

  for (int t = 0; t < n; t++) {
    double prediccion = beta(0);                         // mu
    for (int i = 1; i <= q && t - i >= 0; i++)
      prediccion += beta(i) * e(t - i);                  // + theta_i * e(t-i)
    e(t) = x(t) - prediccion;
    if (!isfinite(e(t)) || fabs(e(t)) > 1e6) return INFINITY;
  }
  return e.squaredNorm();                                // sum e(t)^2
}

/*
 * residualesARLargo (Hannan-Rissanen, paso 1)
 * -------------------------------------------
 * Ajusta x(t) = a0 + a1 x(t-1) + ... + am x(t-m) por mínimos cuadrados.
 * Sus residuales son una primera estimación de las innovaciones: ehat(t)
 * (ehat(t) = 0 para t < m).
 *
 *       fila r de X = [1, x(t-1), ..., x(t-m)]   con t = m + r
 *       y           = x(t)
 */
bool residualesARLargo(const VectorXd& x, int m, VectorXd& ehat) {
  const int n = x.size();
  const int filas = n - m;
  if (filas <= m + 1) return false;

  MatrixXd X(filas, m + 1);
  for (int r = 0; r < filas; r++) {
    const int t = m + r;
    X(r, 0) = 1.0;
    for (int j = 1; j <= m; j++) X(r, j) = x(t - j);
  }
  const VectorXd y = x.tail(filas);

  VectorXd a;
  if (!minimosCuadrados(X, y, a)) return false;

  ehat = VectorXd::Zero(n);
  ehat.tail(filas) = y - X * a;                          // residuales del AR(m)
  return true;
}

/*
 * valoresInicialesHR (Hannan-Rissanen, paso 2)
 * --------------------------------------------
 * Con las innovaciones estimadas, el MA(q) se vuelve una regresión lineal:
 *       fila r de X = [1, ehat(t-1), ..., ehat(t-q)]   con t = m + q + r
 *       y           = x(t)
 * La solución beta = (mu, theta1..thetaq) son los parámetros del modelo.
 */
bool valoresInicialesHR(const VectorXd& x, const VectorXd& ehat, int q, int m, VectorXd& beta) {
  const int n = x.size();
  const int inicio = m + q;
  const int filas = n - inicio;
  if (filas <= q + 1) return false;

  MatrixXd X(filas, q + 1);
  for (int r = 0; r < filas; r++) {
    const int t = inicio + r;
    X(r, 0) = 1.0;
    for (int j = 1; j <= q; j++) X(r, j) = ehat(t - j);
  }
  return minimosCuadrados(X, x.tail(filas), beta);
}

/*
 * esInvertible
 * ------------
 * El MA(q) es invertible si las raíces de 1 + theta1 z + ... + thetaq z^q
 * están FUERA del círculo unitario. Equivalente: los autovalores de la
 * matriz compañera de z^q + theta1 z^(q-1) + ... + thetaq (que son las raíces
 * inversas) tienen módulo < 1.
 *
 *          | -theta1 -theta2 ... -thetaq |
 *     C =  |    1       0    ...    0    |
 *          |    0       1    ...    0    |
 *          |   ...                       |
 *
 * Se usa LIMITE_INVERTIBLE (< 1) como margen: thetas casi unitarias hacen que
 * la recursión CSS olvide muy lento el arranque e(t<0) = 0.
 */
bool esInvertible(const VectorXd& beta) {
  const int q = beta.size() - 1;
  if (q == 0) return true;
  if (q == 1) return fabs(beta(1)) < LIMITE_INVERTIBLE;

  MatrixXd C = MatrixXd::Zero(q, q);
  for (int j = 0; j < q; j++) C(0, j) = -beta(j + 1);
  for (int i = 1; i < q; i++) C(i, i - 1) = 1.0;

  Eigen::EigenSolver<MatrixXd> es(C, false);      // false: solo autovalores
  if (es.info() != Eigen::Success) return false;
  return (es.eigenvalues().array().abs() < LIMITE_INVERTIBLE).all();
}

/*
 * residualesYJacobianoCSS
 * -----------------------
 * Misma recursión que residualesCSS() y, en la misma pasada, el jacobiano
 * J(t, j) = d e(t) / d beta_j, obtenido derivando la recursión:
 *
 *     e(t)   =  x(t) - mu - sum_i theta_i e(t-i)
 *     J(t,0) = -1      - sum_i theta_i J(t-i, 0)        (d/d mu)
 *     J(t,j) = -e(t-j) - sum_i theta_i J(t-i, j)        (d/d theta_j)
 *
 * (el término -e(t-j) sale de la regla del producto; para t-j < 0 vale 0).
 * Devuelve SSE = sum e(t)^2, o INFINITY si la recursión explota.
 */
double residualesYJacobianoCSS(const VectorXd& x, const VectorXd& beta,
                               VectorXd& e, MatrixXd& J) {
  const int n = x.size();
  const int q = beta.size() - 1;
  e = VectorXd::Zero(n);
  J = MatrixXd::Zero(n, q + 1);

  for (int t = 0; t < n; t++) {
    double prediccion = beta(0);
    for (int i = 1; i <= q && t - i >= 0; i++) prediccion += beta(i) * e(t - i);
    e(t) = x(t) - prediccion;
    if (!isfinite(e(t)) || fabs(e(t)) > 1e6) return INFINITY;

    J(t, 0) = -1.0;
    for (int j = 1; j <= q; j++) J(t, j) = (t - j >= 0) ? -e(t - j) : 0.0;
    for (int i = 1; i <= q && t - i >= 0; i++) J.row(t) -= beta(i) * J.row(t - i);
  }
  return e.squaredNorm();
}

/*
 * refinarCSS_LM  (OPTIMIZACIÓN NO LINEAL)
 * ---------------------------------------
 * Parte de beta = valores de Hannan-Rissanen y minimiza SSE(beta) con
 * Levenberg-Marquardt:
 *
 *   1. Con el jacobiano J y los residuales e del beta actual se resuelve
 *          (J'J + lambda * diag(J'J)) * paso = -J'e
 *      lambda chico  -> paso de Gauss-Newton (rápido cerca del mínimo)
 *      lambda grande -> paso corto en dirección del gradiente (seguro)
 *   2. Si beta + paso reduce el SSE y sigue siendo invertible: se acepta y
 *      lambda /= 10. Si no: se rechaza y lambda *= 10.
 *   3. Se repite hasta LM_MAX_ITER o hasta que la mejora relativa < LM_TOL_REL.
 *
 * Minimizar el SSE = maximizar la verosimilitud gaussiana condicional.
 * Devuelve el número de iteraciones usadas (-1 si no se pudo iniciar).
 * Si no encuentra mejora, beta conserva los valores de Hannan-Rissanen.
 */
int refinarCSS_LM(const VectorXd& x, VectorXd& beta) {
  VectorXd e, eN;
  MatrixXd J, JN;
  double sse = residualesYJacobianoCSS(x, beta, e, J);
  if (!isfinite(sse)) return -1;

  double lambda = 1e-3;
  int k = 0;
  for (; k < LM_MAX_ITER; k++) {
    MatrixXd M = J.transpose() * J;                    // (q+1) x (q+1)
    M.diagonal() *= (1.0 + lambda);
    VectorXd paso  = M.ldlt().solve(-J.transpose() * e);
    VectorXd betaN = beta + paso;

    double sseN = residualesYJacobianoCSS(x, betaN, eN, JN);
    if (isfinite(sseN) && sseN < sse && esInvertible(betaN)) {
      const double mejora = (sse - sseN) / sse;
      beta = betaN; e = eN; J = JN; sse = sseN;        // paso aceptado
      lambda = fmax(lambda / 10.0, 1e-12);
      if (mejora < LM_TOL_REL) { k++; break; }
    } else {
      lambda *= 10.0;                                  // paso rechazado
      if (lambda > 1e10) { k++; break; }               // ya no hay mejora posible
    }
    yield();
  }
  return k;
}

// ============================================================
// MODELO MA(q) DE UNA VARIABLE (temperatura o humedad)
// ============================================================

struct ModeloMA {
  const char* nombre;
  const char* letra;     // "T" / "H"
  const char* unidad;
  float lo, hi;          // límites físicos del pronóstico
  float escMin, escMax;  // escala fija de la gráfica (NAN = automática)

  Serie serie;

  // Modelo seleccionado
  bool   ok = false;
  int    q = 0;
  double mu = NAN, theta[Q_MAX] = {0}, sigma2 = NAN;
  int    nAjuste = 0;
  Metricas ajuste;                       // residuales CSS en la ventana
  double aic[Q_MAX + 1], bic[Q_MAX + 1]; // tabla de selección del orden
  // Diagnóstico del optimizador por orden q:
  //   sseHR  : SSE con los valores iniciales de Hannan-Rissanen
  //   sseOpt : SSE después de Levenberg-Marquardt
  //   iterLM : iteraciones usadas (-1 = no se refinó)
  double sseHR[Q_MAX + 1], sseOpt[Q_MAX + 1];
  int    iterLM[Q_MAX + 1];

  // Innovaciones recientes: eps[0] = e(t), eps[1] = e(t-1), ...
  float eps[Q_MAX] = {0};

  // Evaluación fuera de muestra a 1 paso
  float    predSig  = NAN;
  float    predEval = NAN;
  Metricas unPaso;

  // Historia corta para la gráfica
  float histReal[GRAF_HIST_MUESTRAS];
  float histPred[GRAF_HIST_MUESTRAS];
  int   histHead = 0, histCount = 0;

  ModeloMA(const char* n, const char* l, const char* u, float lo_, float hi_,
           float escMin_ = NAN, float escMax_ = NAN)
    : nombre(n), letra(l), unidad(u), lo(lo_), hi(hi_), escMin(escMin_), escMax(escMax_) {
    for (int i = 0; i <= Q_MAX; i++) {
      aic[i] = bic[i] = sseHR[i] = sseOpt[i] = NAN;
      iterLM[i] = -1;
    }
  }

  // X(t+h) = mu + sum_{i=h..q} theta_i e(t+h-i)   (h > q -> mu)
  float pronosticoCrudo(int h) const {
    if (!ok) return NAN;
    double p = mu;
    for (int i = h; i <= q; i++) p += theta[i - 1] * eps[i - h];
    return (float)p;
  }
  float pronostico(int h) const {
    float p = pronosticoCrudo(h);
    if (!isnan(p)) { if (p < lo) p = lo; if (p > hi) p = hi; }
    return p;
  }

  // Error estándar del pronóstico a h pasos (pesos psi del MA: 1, theta1, ...):
  //   Var[e(t+h|t)] = sigma2 * (1 + theta1^2 + ... + theta_{h-1}^2),  theta_j = 0 si j > q
  float errorPronostico(int h) const {
    if (!ok || isnan(sigma2)) return NAN;
    double v = 1.0;
    for (int j = 1; j < h && j <= q; j++) v += theta[j - 1] * theta[j - 1];
    return (float)sqrt(sigma2 * v);
  }

  float histRealAt(int i) const { return histReal[(histHead - histCount + i + 2 * GRAF_HIST_MUESTRAS) % GRAF_HIST_MUESTRAS]; }
  float histPredAt(int i) const { return histPred[(histHead - histCount + i + 2 * GRAF_HIST_MUESTRAS) % GRAF_HIST_MUESTRAS]; }

  void actualizar(float x, bool evaluar) {
    predEval = evaluar ? predSig : NAN;
    if (!isnan(predEval)) unPaso.agregar(x, predEval);

    histReal[histHead] = x;
    histPred[histHead] = predEval;
    histHead = (histHead + 1) % GRAF_HIST_MUESTRAS;
    if (histCount < GRAF_HIST_MUESTRAS) histCount++;

    // Nueva innovación e(t) = x(t) - X_hat(t|t-1)
    if (ok) {
      float e = x - pronosticoCrudo(1);
      if (!isfinite(e) || fabsf(e) > 1e3f) {     // recursión inestable: se reinicia
        memset(eps, 0, sizeof(eps));
      } else {
        for (int i = Q_MAX - 1; i > 0; i--) eps[i] = eps[i - 1];
        eps[0] = e;
      }
    }

    serie.push(x);
    predSig = pronostico(1);
  }

  void reiniciar() {           // hueco largo: se conservan los parámetros
    serie.limpiar();
    histHead = histCount = 0;
    memset(eps, 0, sizeof(eps));
    predSig = predEval = NAN;
  }

  // Ajusta MA(0..Q_MAX) sobre la ventana y elige q por AIC
  void ajustar() {
    const int n = serie.count;
    if (n < N_MIN_AJUSTE) return;

    // Copia la ventana (buffer circular) a un vector de Eigen
    VectorXd x(n);
    for (int i = 0; i < n; i++) x(i) = serie.get(i);
    const double media = x.mean();

    // Hannan-Rissanen paso 1: innovaciones estimadas con un AR(m) largo
    const int m = (n > 10 * M_AR_HR) ? M_AR_HR : 2;
    VectorXd ehat;
    const bool hrOk = residualesARLargo(x, m, ehat);

    Serial.printf("[DEBUG %s] n=%d, m=%d, hrOk=%d\n", nombre, n, m, hrOk ? 1 : 0);

    int      mejorQ = -1;
    VectorXd mejorBeta;
    double   mejorSSE = INFINITY;

    for (int qq = 0; qq <= Q_MAX; qq++) {
      aic[qq] = bic[qq] = sseHR[qq] = sseOpt[qq] = NAN;
      iterLM[qq] = -1;

      // a) Valores iniciales. MA(0) es solo la media (ya es el óptimo);
      //    para qq > 0 se usa Hannan-Rissanen paso 2.
      VectorXd beta = VectorXd::Zero(qq + 1);
      beta(0) = media;
      bool inicioOk = (qq == 0) || (hrOk && valoresInicialesHR(x, ehat, qq, m, beta));


      // b) Igual que statsmodels: si los valores iniciales no se pudieron
      //    calcular o no son invertibles, se arranca con thetas = 0 (que siempre
      //    es invertible) y el optimizador se encarga del resto.
      if (!inicioOk || !esInvertible(beta)) {
        Serial.printf("  q=%d: inicio HR no invertible -> thetas = 0. HR:", qq);
        for (int j = 1; j <= qq && inicioOk; j++) Serial.printf(" %.3f", beta(j));
        Serial.println();
        beta.setZero();
        beta(0) = media;
      }

      VectorXd e;
      sseHR[qq] = residualesCSS(x, beta, e);

      // c) Optimización no lineal: minimiza SSE con Levenberg-Marquardt
      if (USAR_REFINAMIENTO_LM && qq > 0 && isfinite(sseHR[qq]))
        iterLM[qq] = refinarCSS_LM(x, beta);

      // SSE final por la recursión CSS (INFINITY si la recursión explota)
      const double sse = residualesCSS(x, beta, e);
      sseOpt[qq] = sse;

      if (isfinite(sse) && sse > 0) {
        const double s2   = sse / n;
        const double logL = -0.5 * n * (log(2.0 * M_PI * s2) + 1.0);
        const int    kPar = qq + 2;                    // mu, thetas y sigma2
        aic[qq] = -2.0 * logL + 2.0 * kPar;
        bic[qq] = -2.0 * logL + kPar * log((double)n);
        if (mejorQ < 0 || aic[qq] < aic[mejorQ]) {
          mejorQ = qq; mejorBeta = beta; mejorSSE = sse;
        }
      } else {
        Serial.printf("  q=%d: descartado (SSE invalido: %.4f)\n", qq, sse);
        aic[qq] = bic[qq] = NAN;
      }
      yield();
    }
    if (mejorQ < 0) return;

    // Guarda el modelo elegido
    ok      = true;
    q       = mejorQ;
    mu      = mejorBeta(0);
    for (int i = 0; i < Q_MAX; i++) theta[i] = (i < q) ? mejorBeta(i + 1) : 0.0;
    nAjuste = n;
    sigma2  = mejorSSE / n;

    // Residuales del modelo elegido: métricas de ajuste e innovaciones actuales
    VectorXd e;
    residualesCSS(x, mejorBeta, e);
    ajuste.limpiar();
    for (int t = 0; t < n; t++) ajuste.agregar(x(t), x(t) - e(t));   // pred = x - e
    for (int i = 0; i < Q_MAX; i++) eps[i] = (i < q) ? e(n - 1 - i) : 0.0f;   // eps[0] = e(t)
    predSig = pronostico(1);
  }
};

ModeloMA maT("Temperatura", "T", "C", -INFINITY, INFINITY, GRAF_T_MIN, GRAF_T_MAX);
ModeloMA maH("Humedad", "H", "%", 0.0f, 100.0f, GRAF_H_MIN, GRAF_H_MAX);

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
    if (salto < 0 || salto > MAX_HUECO_MUESTRAS) {           // reloj hacia atrás o hueco largo
      if (REINICIAR_EN_HUECO) {
        Serial.printf("-> Hueco de %ld min: se reinicia la serie\n", (long)(salto * INTERVALO_MIN));
        maT.reiniciar();
        maH.reiniciar();
      } else {
        Serial.printf("-> Hueco de %ld min: se conserva la serie\n", (long)(salto * INTERVALO_MIN));
      }
    } else {
      // Huecos cortos: se repite el último valor (sin evaluar errores)
      for (int64_t i = 1; i < salto; i++) {
        maT.actualizar(maT.serie.ultimo(), false);
        maH.actualizar(maH.serie.ultimo(), false);
        muestrasDesdeAjuste++;
      }
    }
  }
  maT.actualizar(t, true);
  maH.actualizar(h, true);
  muestrasDesdeAjuste++;
  ultimaMuestraAbs = muestraAbs;
  hayMuestra = true;
  return true;
}

bool necesitaAjuste() {
  if (maT.serie.count < N_MIN_AJUSTE) return false;
  return !maT.ok || !maH.ok || muestrasDesdeAjuste >= REAJUSTE_MUESTRAS;
}

void ajustarModelos() {
  if (ENABLE_SCREEN) {
    display.fillRect(0, 54, SCREEN_WIDTH, 10, SSD1306_BLACK);
    display.setTextSize(1);
    display.setCursor(0, 54);
    display.print("Estimando MA(q)...");
    display.display();
  }
  unsigned long t0 = millis();
  maT.ajustar();
  maH.ajustar();
  duracionAjusteMs = millis() - t0;
  muestrasDesdeAjuste = 0;
  Serial.printf("-> MA re-estimado (HR%s) en %lu ms: T MA(%d), H MA(%d)\n",
                USAR_REFINAMIENTO_LM ? " + LM" : "", duracionAjusteMs, maT.q, maH.q);
}

/*
 * precargarDesdeSD
 * ----------------
 * Lee el final de /datos_clima.csv y vuelve a pasar los últimos ~N registros
 * por registrarMuestra(). Acepta los dos formatos usados por los sketches:
 *   Fecha,Hora,T,H                                     (sketch base)
 *   Fecha,Hora,T_orig,H_orig,T_corr,H_corr[,pred...]   (sketches GM / este)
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
                (unsigned long)leidas, maT.serie.count, N_VALORES);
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
  if (maT.ok && maH.ok) display.printf("MA   T:%.1fC H:%.0f%%", maT.predSig, maH.predSig);
  else {
    char f[12];
    fmtFaltan(f, sizeof(f), maT.serie.count);
    display.printf("MA: faltan %s", f);
  }

  display.setCursor(0, 54);
  display.print(sdOK ? "SD:OK" : "SD:ERR");
  display.print("  [BTN] MA(q)");
}

void dibujarModelo(const ModeloMA& m) {
  char s[16];
  display.setTextSize(1);
  display.setCursor(0, 0);
  if (!m.ok) {
    display.printf("MA(q) %s\n\n", m.nombre);
    char f[12];
    fmtFaltan(f, sizeof(f), m.serie.count);
    display.printf("Ciclo de 24h: faltan\n%s\n", f);
    display.printf("\nHist: %d/%d", m.serie.count, N_VALORES);
    return;
  }
  display.printf("MA(%d) %s\n", m.q, m.nombre);
  display.printf("mu = %.4f\n", m.mu);
  // thetas en dos columnas (3 renglones para q <= 5)
  for (int i = 0; i < Q_MAX; i += 2) {
    if (i < m.q) display.printf("t%d=%7.3f", i + 1, m.theta[i]);
    if (i + 1 < m.q) display.printf(" t%d=%7.3f", i + 2, m.theta[i + 1]);
    display.print("\n");
  }
  if (m.q == 0) {
    display.setCursor(0, 16);
    display.print("(sin thetas: X=mu+e)");
  }
  display.setCursor(0, 40);
  display.printf("s2=%.4f AIC=%.0f\n", m.sigma2, m.aic[m.q]);
  fmt(s, sizeof(s), m.predSig, 2);
  display.printf("Pred +%dm: %s %s\n", INTERVALO_MIN, s, m.unidad);
  display.printf("Reajuste en %d min", max(0, REAJUSTE_MUESTRAS - muestrasDesdeAjuste) * INTERVALO_MIN);
}

void dibujarErrores(const ModeloMA& m) {
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.printf("MA(%d) %s  errores\n", m.q, m.letra);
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
 *   Renglón 0  : "T MA(2) 23.4>23.6C"  = variable, orden, lectura actual > pronóstico +5 min
 *   Área       : lecturas (línea continua; cada columna = promedio de GRAF_AGRUPAR
 *                mediciones), predicción a 1 paso que se hizo para cada lectura
 *                (puntos, también promediada), pronóstico futuro (línea con una cruz en
 *                cada paso) y banda de predicción del 95 % (rayitas horizontales
 *                arriba y abajo de cada paso)
 *   Arriba     : un triángulo invertido sobre cada punto predicho por el modelo
 *                (h <= q) y un punto sobre los que ya son la media (h > q)
 *   Bajo el eje: marcas de tiempo hacia atrás (cada 1, 2, 3, 6... h según GRAF_AGRUPAR)
 *                y un triángulo donde empieza el pronóstico
 *   Pie        : mínimo..máximo de lo que se ve (la escala agrega GRAF_MARGEN arriba
 *                y abajo), separación de las marcas ("|=3h")
 *                y horizonte del pronóstico
 */
void dibujarGrafica(const ModeloMA& m) {
  const int Y0 = 10, Y1 = 52;                 // área de la gráfica
  const int XA = GRAF_HIST - 1;               // x de "ahora" (última lectura)
  const int nh = m.histCount;
  const int MUESTRAS_HORA = 60 / INTERVALO_MIN;

  // Pronóstico h = 1..GRAF_FUT_PASOS y su error estándar
  float fut[GRAF_FUT_PASOS + 1], se[GRAF_FUT_PASOS + 1];
  for (int h = 1; h <= GRAF_FUT_PASOS; h++) {
    fut[h] = m.pronostico(h);
    se[h]  = m.errorPronostico(h);
  }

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
  if (isinf(mn)) { display.printf("MA %s sin datos", m.letra); return; }

  // Escala fija (si está definida para esta variable)
  const bool escalaFija = !isnan(m.escMin) && !isnan(m.escMax) && m.escMax > m.escMin;
  if (escalaFija) { mn = m.escMin; mx = m.escMax; }

  // Encabezado: lectura actual > pronóstico a +INTERVALO_MIN
  const float real = (nh > 0) ? m.histRealAt(nh - 1) : NAN;
  char sr[12], sp[12];
  fmt(sr, sizeof(sr), real, 1);
  fmt(sp, sizeof(sp), fut[1], 1);
  if (m.ok) display.printf("%s MA(%d) %s>%s%s", m.letra, m.q, sr, sp, m.unidad);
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
    //   triángulo invertido = paso que sale del modelo (h <= q, usa los theta)
    //   punto               = paso que ya es solo la media mu (h > q)
    if (h <= m.q) display.fillTriangle(x - 1, Y0 - 2, x + 1, Y0 - 2, x, Y0 - 1, SSD1306_WHITE);
    else          display.drawPixel(x, Y0 - 2, SSD1306_WHITE);
    xp = x; yp = y;
  }
}

// Tabla de selección del orden (cuaderno: "COMPARACIÓN DE MODELOS MA(q)")
void dibujarTablaAIC(const ModeloMA& m) {
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.printf("MA(q) %s  orden AIC\n", m.letra);
  display.println("q        AIC      BIC");
  for (int qq = 0; qq <= Q_MAX; qq++) {
    char a[12], b[12];
    fmt(a, sizeof(a), m.aic[qq], 1);
    fmt(b, sizeof(b), m.bic[qq], 1);
    display.printf("%d%c%9s%9s\n", qq, (m.ok && qq == m.q) ? '*' : ' ', a, b);
  }
}

void dibujarPantalla(const RtcDateTime& now, float temperatura, float humedad) {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  if (pantalla == 0) {
    dibujarPrincipal(now, temperatura, humedad);
  } else {
    const ModeloMA& m = ((pantalla - 1) / SUBPANTALLAS == 0) ? maT : maH;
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
void imprimirBloque(const ModeloMA& m) {
  Serial.printf("--- %s (real = %.2f %s) ---\n", m.nombre, m.serie.ultimo(), m.unidad);
  if (!m.ok) { Serial.printf("Modelo no estimado (hist %d/%d)\n", m.serie.count, N_MIN_AJUSTE); return; }
  Serial.printf("Modelo MA(%d) ajustado con n=%d  (reajuste en %d min)\n",
                m.q, m.nAjuste, max(0, REAJUSTE_MUESTRAS - muestrasDesdeAjuste) * INTERVALO_MIN);
  Serial.printf("const (mu)       = %.6f\n", m.mu);
  for (int i = 0; i < m.q; i++) Serial.printf("ma.L%d            = %.6f\n", i + 1, m.theta[i]);
  Serial.printf("sigma2           = %.6f\n", m.sigma2);
  Serial.printf("Estimador: %s\n", USAR_REFINAMIENTO_LM ? "Hannan-Rissanen + CSS/Levenberg-Marquardt"
                                                       : "Hannan-Rissanen");
  Serial.println("  q          AIC          BIC       SSE_HR      SSE_opt  iter");
  for (int qq = 0; qq <= Q_MAX; qq++)
    Serial.printf("  %d %12.3f %12.3f %12.5f %12.5f %5d%s\n", qq, m.aic[qq], m.bic[qq],
                  m.sseHR[qq], m.sseOpt[qq], m.iterLM[qq], qq == m.q ? "  <-" : "");
  Serial.printf("Ajuste   RMSE=%.6f MAE=%.6f R2=%.6f\n", m.ajuste.rmse(), m.ajuste.mae(), m.ajuste.r2());
  Serial.printf("1 paso   pred usada=%.4f  RMSE=%.6f MAE=%.6f MAPE=%.4f%% R2=%.6f n=%lu\n",
                m.predEval, m.unPaso.rmse(), m.unPaso.mae(), m.unPaso.mape(), m.unPaso.r2(),
                (unsigned long)m.unPaso.n);
  Serial.print("Pronostico h=1..q+1:");
  for (int h = 1; h <= m.q + 1; h++) Serial.printf(" %.3f", m.pronostico(h));
  Serial.println();
}

void imprimirMetricas(const RtcDateTime& t) {
  Serial.println("=======================================================");
  Serial.printf("MA(q) | %02d/%02d/%04d %02d:%02d | cada %d min | hist %d/%d\n",
                t.Day(), t.Month(), t.Year(), t.Hour(), t.Minute(), INTERVALO_MIN, maT.serie.count, N_VALORES);
  imprimirBloque(maT);
  imprimirBloque(maH);
  Serial.println("=======================================================");
}

void guardarSD(const RtcDateTime& now, float refT, float refH, float t, float h) {
  if (!sdOK) return;

  // Mismo formato que los otros sketches; el pronóstico guardado es el que
  // el MA(q) hizo para ESTA muestra.
  File f = SD.open("/datos_clima.csv", FILE_APPEND);
  if (f) {
    f.printf("%02d/%02d/%04d,%02d:%02d:%02d,%.2f,%.2f,%.2f,%.2f,",
             now.Day(), now.Month(), now.Year(), now.Hour(), now.Minute(), now.Second(),
             refT, refH, t, h);
    if (!isnan(maT.predEval) && !isnan(maH.predEval)) f.printf("%.2f,%.2f\n", maT.predEval, maH.predEval);
    else f.print(",\n");
    f.close();
  } else {
    Serial.println("-> Error abriendo datos_clima.csv");
  }

  // Pronósticos y orden del modelo en cada muestra
  f = SD.open("/modelo_ma.csv", FILE_APPEND);
  if (f) {
    if (f.size() == 0) f.println("Fecha,Hora,T,H,T_pred,H_pred,q_T,mu_T,q_H,mu_H");
    f.printf("%02d/%02d/%04d,%02d:%02d:%02d,%.2f,%.2f,",
             now.Day(), now.Month(), now.Year(), now.Hour(), now.Minute(), now.Second(), t, h);
    if (isnan(maT.predEval)) f.print(","); else f.printf("%.4f,", maT.predEval);
    if (isnan(maH.predEval)) f.print(","); else f.printf("%.4f,", maH.predEval);
    if (maT.ok) f.printf("%d,%.6f,", maT.q, maT.mu); else f.print(",,");
    if (maH.ok) f.printf("%d,%.6f\n", maH.q, maH.mu); else f.print(",\n");
    f.close();
  }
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
      if (maT.ok && maH.ok) Serial.printf("MA T: %.1f C  H: %.0f %% | ", maT.predSig, maH.predSig);
      Serial.println(sdOK ? "SD: OK" : "SD: ERROR");
    }

    // ==========================================
    // UNA MUESTRA CADA INTERVALO_MIN MINUTOS: MA(q) y SD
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

  // Captura de pantalla: se toma del búfer ya dibujado (la imagen exacta de la OLED)
  if (pedirCaptura) {
    pedirCaptura = false;
    capturarPantalla(now);
  }

  delay(10);
}

SET_LOOP_TASK_STACK_SIZE(16 * 1024);
