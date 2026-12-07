/*
 * MINI ESTACIÓN T/H - MODELO MA(q) CON LA LIBRERÍA CTSA (versión simplificada)
 * ===========================================================================
 *    X(t) = mu + e(t) + theta1 e(t-1) + ... + thetaq e(t-q)
 *
 * Toda la estadística la hace la librería CTSA (C, BSD-3, https://github.com/rafat/ctsa),
 * que viene copiada en src/ctsa/. Es el equivalente en C de:
 *
 *    statsmodels:  ARIMA(x, order=(0, 0, q), trend="c").fit()
 *    CTSA:         sarimax_init(p=0, d=0, q, ...  imean=1, N)  +  sarimax_exec()
 *
 * Funcionamiento:
 *   1. Una muestra cada INTERVALO_MIN = 5 min; se guardan las últimas 288 (24 h).
 *   2. Con 288 muestras se ajustan MA(0) ... MA(5) con CTSA (CSS + máxima
 *      verosimilitud) y se queda el de menor AIC. Se re-ajusta cada hora.
 *   3. Pronóstico con sarimax_predict(): se recalcula con cada muestra nueva.
 *   4. Error a 1 paso: cada lectura se compara con lo que se predijo para ella.
 *
 * OJO con el signo de theta: CTSA usa la convención de Box-Jenkins
 *    X(t) = mu + e(t) - theta1 e(t-1) - ...
 * y statsmodels / el cuaderno usan "+". Aquí se guardan y muestran con la
 * convención del cuaderno: theta = -theta_ctsa.
 *
 * PANTALLAS (pulsador en PIN_BOTON contra GND):
 *   Principal -> T modelo -> T gráfica -> H modelo -> H gráfica -> Principal
 *   Pulsación corta: siguiente. Larga: principal. 60 s sin pulsar: principal.
 */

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
#include "src/ctsa/ctsa.h"   // librería ARIMA (se compila junto con el sketch)

// --- WI-FI / NTP (solo para poner en hora el RTC) ---
const char* ssid     = "TemakaMB";
const char* password = "pass1234";
const char* ntpServer = "pool.ntp.org";
const long  gmtOffset_sec = -21600;   // -6 horas
const int   daylightOffset_sec = 0;

// --- HARDWARE ---
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define I2C_SDA 21
#define I2C_SCL 22
#define SD_CS   5            // SPI: SCK 18, MISO 19, MOSI 23
#define PIN_BOTON 32         // pulsador a GND (pull-up interno)

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
ThreeWire myWire(25, 26, 27);          // DAT, CLK, RST
RtcDS1302<ThreeWire> Rtc(myWire);
Adafruit_SHT31 sht31 = Adafruit_SHT31();
bool sdOK = false;

// --- PARÁMETROS DEL MODELO ---
#define INTERVALO_MIN      5                          // minutos entre muestras
#define N_VALORES          (24 * 60 / INTERVALO_MIN)  // 288 = 24 h (ventana de ajuste)
#define REAJUSTE_MUESTRAS  12                         // re-ajuste cada 12 muestras = 1 h
#define Q_MAX              5                          // órdenes evaluados: MA(0..5)
#define MAX_HUECO_MUESTRAS 3                          // huecos <= 15 min se rellenan
#define H_PRED             32                         // pasos de pronóstico (~2.7 h)
#define GRAF_HIST          (SCREEN_WIDTH - H_PRED)    // 96 muestras de historia en la gráfica

double ventana[N_VALORES];   // copia lineal de la serie que se le pasa a CTSA

// ============================================================
// MODELO MA(q) DE UNA VARIABLE
// ============================================================
struct ModeloMA {
  const char* nombre;
  const char* unidad;

  // Serie: buffer circular con las últimas N_VALORES muestras
  float serie[N_VALORES];
  int   inicio = 0, cuenta = 0;

  // Modelo elegido (lo llena CTSA)
  sarimax_object obj = nullptr;          // se conserva para pronosticar
  int    q = 0;
  double mu = NAN, theta[Q_MAX] = {0}, sigma2 = NAN;
  double aic[Q_MAX + 1];

  // Pronóstico actual: pred[0] = siguiente muestra (+5 min), pred[h-1] = +h pasos
  double pred[H_PRED];

  // Error a 1 paso (fuera de muestra)
  double sumaErr2 = 0;  long nErr = 0;

  ModeloMA(const char* n, const char* u) : nombre(n), unidad(u) {
    for (int i = 0; i <= Q_MAX; i++) aic[i] = NAN;
    for (int h = 0; h < H_PRED; h++) pred[h] = NAN;
  }

  bool  listo() const       { return obj != nullptr; }
  float valor(int i) const  { return serie[(inicio + i) % N_VALORES]; }   // i = 0 -> más antigua
  float rmse1paso() const   { return nErr ? sqrt(sumaErr2 / nErr) : NAN; }

  // evaluar = true: compara x con lo que se predijo para ella (error a 1 paso)
  void agregar(float x, bool evaluar) {
    if (evaluar && !isnan(pred[0])) { double e = x - pred[0]; sumaErr2 += e * e; nErr++; }
    if (cuenta < N_VALORES) serie[(inicio + cuenta++) % N_VALORES] = x;
    else { serie[inicio] = x; inicio = (inicio + 1) % N_VALORES; }
  }

  void copiarVentana() {
    for (int i = 0; i < cuenta; i++) ventana[i] = valor(i);
  }

  // Ajusta MA(0..Q_MAX) con CTSA y se queda el de menor AIC
  void ajustar() {
    if (cuenta < N_VALORES) return;
    copiarVentana();

    sarimax_object mejor = nullptr;
    for (int qq = 0; qq <= Q_MAX; qq++) {
      //                      p  d  q   P  D  Q  s  r  media  N
      sarimax_object m = sarimax_init(0, 0, qq, 0, 0, 0, 0, 0, 1, N_VALORES);
      sarimax_setMethod(m, 0);                   // 0 = CSS + máxima verosimilitud
      sarimax_exec(m, ventana, NULL);

      bool valido = (m->retval == 1) && isfinite(m->aic);   // 1 = ajuste exitoso
      aic[qq] = valido ? m->aic : NAN;
      if (valido && (mejor == nullptr || m->aic < mejor->aic)) {
        if (mejor) sarimax_free(mejor);
        mejor = m;
      } else {
        sarimax_free(m);
      }
      yield();
    }
    if (mejor == nullptr) return;                // ningún orden convergió: se conserva el anterior

    if (obj) sarimax_free(obj);
    obj    = mejor;
    q      = obj->q;
    mu     = obj->mean;
    sigma2 = obj->var;
    for (int i = 0; i < Q_MAX; i++) theta[i] = (i < q) ? -obj->theta[i] : 0.0;   // signo del cuaderno
  }

  // Pronostica H_PRED pasos a partir de la ventana actual
  void pronosticar() {
    if (!listo() || cuenta < N_VALORES) { for (int h = 0; h < H_PRED; h++) pred[h] = NAN; return; }
    copiarVentana();
    double amse[H_PRED];
    sarimax_predict(obj, ventana, NULL, H_PRED, NULL, pred, amse);
  }

  // Hueco largo en los datos: se descarta la serie y el modelo
  void reiniciar() {
    inicio = cuenta = 0;
    if (obj) { sarimax_free(obj); obj = nullptr; }
    for (int h = 0; h < H_PRED; h++) pred[h] = NAN;
  }
};

ModeloMA maT("Temperatura", "C");
ModeloMA maH("Humedad", "%");

uint32_t ultimaMuestraAbs = 0;    // nº de intervalo de 5 min (desde 2000-01-01)
bool     hayMuestra = false;
int      muestrasDesdeAjuste = 0;

/*
 * registrarMuestra: agrega una muestra a ambas variables, rellenando huecos
 * cortos con el último valor. Devuelve false si el intervalo ya estaba.
 */
bool registrarMuestra(uint32_t muestraAbs, float t, float h) {
  long salto = 1;
  if (hayMuestra) {
    salto = (long)muestraAbs - (long)ultimaMuestraAbs;
    if (salto == 0) return false;
    if (salto < 0 || salto > MAX_HUECO_MUESTRAS) {
      Serial.printf("-> Hueco de %ld min: se reinicia la serie\n", salto * INTERVALO_MIN);
      maT.reiniciar();
      maH.reiniciar();
    } else {
      for (long i = 1; i < salto; i++) {             // se repite el último valor
        maT.agregar(maT.valor(maT.cuenta - 1), false);
        maH.agregar(maH.valor(maH.cuenta - 1), false);
      }
    }
  }
  // Solo se evalúa el error si la predicción era justo para esta muestra
  maT.agregar(t, salto == 1);
  maH.agregar(h, salto == 1);
  muestrasDesdeAjuste++;
  ultimaMuestraAbs = muestraAbs;
  hayMuestra = true;
  return true;
}

// Re-ajusta si toca y recalcula los pronósticos
void actualizarModelos() {
  bool toca = maT.cuenta >= N_VALORES &&
              (!maT.listo() || !maH.listo() || muestrasDesdeAjuste >= REAJUSTE_MUESTRAS);
  if (toca) {
    display.fillRect(0, 54, SCREEN_WIDTH, 10, SSD1306_BLACK);
    display.setCursor(0, 54);
    display.print("Estimando MA(q)...");
    display.display();

    unsigned long t0 = millis();
    maT.ajustar();
    maH.ajustar();
    muestrasDesdeAjuste = 0;
    Serial.printf("-> CTSA ajustó en %lu ms: T MA(%d), H MA(%d)\n", millis() - t0, maT.q, maH.q);
  }
  maT.pronosticar();
  maH.pronosticar();
}

// ============================================================
// PRECARGA DESDE LA SD (para no esperar 24 h tras un reinicio)
// ============================================================
void precargarDesdeSD() {
  File f = SD.open("/datos_clima.csv", FILE_READ);
  if (!f) return;
  // Se leen solo los últimos renglones (hasta un registro por minuto x 24 h)
  size_t bytes = (size_t)(N_VALORES * INTERVALO_MIN + 10) * 80;
  if (f.size() > bytes) { f.seek(f.size() - bytes); f.readStringUntil('\n'); }

  char linea[128];
  while (f.available()) {
    size_t len = f.readBytesUntil('\n', linea, sizeof(linea) - 1);
    linea[len] = '\0';
    int d, mo, y, hh, mi, ss;
    float a, b, c, e;
    int r = sscanf(linea, "%d/%d/%d,%d:%d:%d,%f,%f,%f,%f", &d, &mo, &y, &hh, &mi, &ss, &a, &b, &c, &e);
    float t, h;
    if (r >= 10)     { t = c; h = e; }   // Fecha,Hora,T_orig,H_orig,T_corr,H_corr,...
    else if (r == 8) { t = a; h = b; }   // Fecha,Hora,T,H
    else continue;
    if (isnan(t) || isnan(h)) continue;
    RtcDateTime fecha(y, mo, d, hh, mi, ss);
    registrarMuestra(fecha.TotalSeconds() / (60UL * INTERVALO_MIN), t, h);
  }
  f.close();
  Serial.printf("-> Precarga SD: %d/%d muestras\n", maT.cuenta, N_VALORES);
}

// ============================================================
// PANTALLAS
// ============================================================
#define NUM_PANTALLAS 5     // 0 principal, 1 T modelo, 2 T gráfica, 3 H modelo, 4 H gráfica
int  pantalla = 0;
bool redibujar = true;
unsigned long ultimoBotonMs = 0;

void imprimirFaltan(int cuenta) {
  int minutos = (N_VALORES - cuenta) * INTERVALO_MIN;
  display.printf("faltan %dh%02dm", minutos / 60, minutos % 60);
}

void dibujarPrincipal(const RtcDateTime& now, float t, float h) {
  display.setCursor(28, 0);
  if (now.IsValid()) display.printf("%02d/%02d/%04d", now.Day(), now.Month(), now.Year());
  else display.print("Error RTC");

  display.setTextSize(2);
  display.setCursor(15, 10);
  if (now.IsValid()) display.printf("%02d:%02d:%02d", now.Hour(), now.Minute(), now.Second());
  else display.print("--:--:--");
  display.setTextSize(1);

  display.setCursor(0, 30);
  if (isnan(t) || isnan(h)) display.print("Lect: Error SHT3X");
  else display.printf("Lect T:%.1fC H:%.0f%%", t, h);

  display.setCursor(0, 41);
  if (maT.listo() && maH.listo()) display.printf("MA   T:%.1fC H:%.0f%%", maT.pred[0], maH.pred[0]);
  else { display.print("MA: "); imprimirFaltan(maT.cuenta); }

  display.setCursor(0, 54);
  display.print(sdOK ? "SD:OK" : "SD:ERR");
  display.print("  [BTN] MA(q)");
}

void dibujarModelo(const ModeloMA& m) {
  display.setCursor(0, 0);
  if (!m.listo()) {
    display.printf("MA(q) %s\n\nCiclo de 24h:\n", m.nombre);
    imprimirFaltan(m.cuenta);
    return;
  }
  display.printf("MA(%d) %s\n", m.q, m.nombre);
  display.printf("mu = %.4f\n", m.mu);
  for (int i = 0; i < Q_MAX; i += 2) {                     // thetas en dos columnas
    if (i < m.q)     display.printf("t%d=%7.3f", i + 1, m.theta[i]);
    if (i + 1 < m.q) display.printf(" t%d=%7.3f", i + 2, m.theta[i + 1]);
    display.print("\n");
  }
  display.setCursor(0, 40);
  display.printf("s2=%.4f AIC=%.0f\n", m.sigma2, m.aic[m.q]);
  display.printf("Pred +%dm: %.2f %s\n", INTERVALO_MIN, m.pred[0], m.unidad);
  display.printf("RMSE 1 paso: %.3f", m.rmse1paso());
}

void dibujarGrafica(const ModeloMA& m) {
  const int Y0 = 10, Y1 = SCREEN_HEIGHT - 1;
  const int nh = min(m.cuenta, GRAF_HIST);

  // Escala vertical con la historia visible y el pronóstico
  float mn = INFINITY, mx = -INFINITY;
  for (int i = m.cuenta - nh; i < m.cuenta; i++) { mn = min(mn, m.valor(i)); mx = max(mx, m.valor(i)); }
  for (int h = 0; h < H_PRED; h++) if (!isnan(m.pred[h])) { mn = min(mn, (float)m.pred[h]); mx = max(mx, (float)m.pred[h]); }

  display.setCursor(0, 0);
  if (nh == 0) { display.printf("%s sin datos", m.nombre); return; }
  display.printf("MA%d %.1f-%.1f %s", m.q, mn, mx, m.unidad);
  if (mx - mn < 0.5f) { float c = (mx + mn) / 2; mn = c - 0.25f; mx = c + 0.25f; }
  auto y = [&](float v) { return Y1 - (int)lroundf((v - mn) / (mx - mn) * (Y1 - Y0)); };

  for (int py = Y0; py <= Y1; py += 3) display.drawPixel(GRAF_HIST - 1, py, SSD1306_WHITE);   // "ahora"

  // Historia real
  const int x0 = GRAF_HIST - nh;
  for (int i = 1; i < nh; i++) {
    int k = m.cuenta - nh + i;
    display.drawLine(x0 + i - 1, y(m.valor(k - 1)), x0 + i, y(m.valor(k)), SSD1306_WHITE);
  }
  // Pronóstico (después de q pasos se queda en mu)
  float previo = m.valor(m.cuenta - 1);
  for (int h = 0; h < H_PRED && !isnan(m.pred[h]); h++) {
    display.drawLine(GRAF_HIST - 1 + h, y(previo), GRAF_HIST + h, y(m.pred[h]), SSD1306_WHITE);
    previo = m.pred[h];
  }
}

void dibujarPantalla(const RtcDateTime& now, float t, float h) {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  switch (pantalla) {
    case 0: dibujarPrincipal(now, t, h); break;
    case 1: dibujarModelo(maT);  break;
    case 2: dibujarGrafica(maT); break;
    case 3: dibujarModelo(maH);  break;
    case 4: dibujarGrafica(maH); break;
  }
  display.display();
}

// Pulsador con antirrebote: corta = siguiente, larga = principal
void leerBoton() {
  static bool estable = HIGH, ultimoCrudo = HIGH, largaAtendida = false;
  static unsigned long cambioMs = 0, presionadoMs = 0;
  bool crudo = digitalRead(PIN_BOTON);
  unsigned long ahora = millis();

  if (crudo != ultimoCrudo) { ultimoCrudo = crudo; cambioMs = ahora; }
  if (ahora - cambioMs > 40 && crudo != estable) {
    estable = crudo;
    if (estable == LOW) { presionadoMs = ahora; largaAtendida = false; }
    else if (!largaAtendida) { pantalla = (pantalla + 1) % NUM_PANTALLAS; redibujar = true; ultimoBotonMs = ahora; }
  }
  if (estable == LOW && !largaAtendida && ahora - presionadoMs >= 800) {
    largaAtendida = true; pantalla = 0; redibujar = true; ultimoBotonMs = ahora;
  }
  if (pantalla != 0 && ahora - ultimoBotonMs >= 60000UL) { pantalla = 0; redibujar = true; }
}

// ============================================================
// SALIDA SERIAL Y SD
// ============================================================
void imprimirModelo(const ModeloMA& m) {
  Serial.printf("--- %s ---\n", m.nombre);
  if (!m.listo()) { Serial.printf("Sin modelo (hist %d/%d)\n", m.cuenta, N_VALORES); return; }
  Serial.printf("MA(%d)  mu=%.6f  sigma2=%.6f\n", m.q, m.mu, m.sigma2);
  for (int i = 0; i < m.q; i++) Serial.printf("  ma.L%d = %.6f\n", i + 1, m.theta[i]);
  Serial.print("  AIC q=0..5:");
  for (int qq = 0; qq <= Q_MAX; qq++) Serial.printf(" %.2f%s", m.aic[qq], qq == m.q ? "*" : "");
  Serial.printf("\n  Pred +%d min: %.3f   RMSE 1 paso: %.4f (n=%ld)\n",
                INTERVALO_MIN, m.pred[0], m.rmse1paso(), m.nErr);
}

void guardarSD(const RtcDateTime& now, float refT, float refH, float t, float h,
               double predT, double predH) {
  if (!sdOK) return;
  File f = SD.open("/datos_clima.csv", FILE_APPEND);
  if (!f) { Serial.println("-> Error abriendo datos_clima.csv"); return; }
  f.printf("%02d/%02d/%04d,%02d:%02d:%02d,%.2f,%.2f,%.2f,%.2f,",
           now.Day(), now.Month(), now.Year(), now.Hour(), now.Minute(), now.Second(), refT, refH, t, h);
  if (!isnan(predT) && !isnan(predH)) f.printf("%.2f,%.2f\n", predT, predH);
  else f.print(",\n");
  f.close();
}

// ============================================================
// SETUP
// ============================================================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BOTON, INPUT_PULLUP);

  Wire.begin(I2C_SDA, I2C_SCL);
  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("Iniciando Sistema...");
  display.display();

  // MicroSD
  sdOK = SD.begin(SD_CS);
  display.println(sdOK ? "SD OK!" : "Error SD!");
  display.display();
  if (sdOK) {
    File file = SD.open("/datos_clima.csv", FILE_APPEND);
    if (file) {
      if (file.size() == 0)
        file.println("Fecha,Hora,temp_original,humedad_original,temp_correjida,humedad_correjida,temp_pronosticada,humedad_pronosticada");
      file.close();
    }
  }

  // Reloj y sensor
  Rtc.Begin();
  Rtc.SetIsWriteProtected(false);
  if (!Rtc.GetIsRunning()) Rtc.SetIsRunning(true);
  if (!sht31.begin(0x44)) Serial.println(F("Error: No se encontro el SHT3X."));

  // NTP solo si el RTC no tiene una hora válida
  RtcDateTime now = Rtc.GetDateTime();
  if (!now.IsValid() || now < RtcDateTime(2026, 10, 1, 10, 0, 0)) {
    display.println("Buscando WiFi...");
    display.display();
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid, password);
    for (int i = 0; i < 20 && WiFi.status() != WL_CONNECTED; i++) delay(500);
    if (WiFi.status() == WL_CONNECTED) {
      configTime(gmtOffset_sec, daylightOffset_sec, ntpServer);
      struct tm ti;
      if (getLocalTime(&ti, 5000))
        Rtc.SetDateTime(RtcDateTime(ti.tm_year + 1900, ti.tm_mon + 1, ti.tm_mday, ti.tm_hour, ti.tm_min, ti.tm_sec));
      WiFi.disconnect();
    }
  }

  // Historial de la SD y primer ajuste
  if (sdOK) {
    display.println("Precargando SD...");
    display.display();
    precargarDesdeSD();
    actualizarModelos();
  }
}

// ============================================================
// LOOP
// ============================================================
void loop() {
  static unsigned long ultimaLecturaMs = 0;
  static RtcDateTime now;
  static float refT = NAN, refH = NAN, temperatura = NAN, humedad = NAN;

  leerBoton();

  if (millis() - ultimaLecturaMs >= 500) {
    ultimaLecturaMs = millis();
    redibujar = true;

    now  = Rtc.GetDateTime();
    refT = sht31.readTemperature();
    refH = sht31.readHumidity();
    temperatura = 5.301868409 + 0.702422691 * refT;    // corrección del sensor
    humedad     = 32.60425363 + 0.6384588546 * refH;

    // Una muestra cada INTERVALO_MIN minutos (alineada al reloj)
    if (now.IsValid() && !isnan(temperatura) && !isnan(humedad)) {
      double predT = maT.pred[0], predH = maH.pred[0];   // lo que se predijo para esta muestra
      uint32_t muestraAbs = now.TotalSeconds() / (60UL * INTERVALO_MIN);

      if (registrarMuestra(muestraAbs, temperatura, humedad)) {
        Serial.printf(">>> %02d/%02d/%04d %02d:%02d  T=%.2f H=%.2f\n", now.Day(), now.Month(),
                      now.Year(), now.Hour(), now.Minute(), temperatura, humedad);
        guardarSD(now, refT, refH, temperatura, humedad, predT, predH);
        actualizarModelos();
        imprimirModelo(maT);
        imprimirModelo(maH);
      }
    }
  }

  if (redibujar) {
    redibujar = false;
    dibujarPantalla(now, temperatura, humedad);
  }
  delay(10);
}
