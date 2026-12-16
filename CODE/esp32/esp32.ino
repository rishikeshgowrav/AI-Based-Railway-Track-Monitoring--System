#include <TinyGPS++.h>
#include <TinyGPSPlus.h>

/*
  ESP32 RAILWAY CRACK & VIBRATION SEVERITY ROBOT
  ------------------------------------------------
  Motors:
    IN1 = 5, IN2 = 18, IN3 = 19, IN4 = 23
    ENA = 16, ENB = 17

  MPU6050:
    SDA = 21, SCL = 22, address = 0x68

  GPS NEO-6M:
    GPS TX -> ESP32 GPIO26 (RX)
    GPS RX -> ESP32 GPIO27 (TX)

  Flask endpoint:
    http://192.168.29.159:5000/api/telemetry

  GPS fallback:
    Vijayawada, Andhra Pradesh: 16.5062, 80.6480
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <TinyGPS++.h>
#include <math.h>

// ================ WIFI SETTINGS ================
const char* WIFI_SSID = "IQOO 15R";
const char* WIFI_PASSWORD = "12345678";

const char* SERVER_URL =
  "http://10.161.28.60:5000/api/telemetry";

// ================ MOTOR PINS ===================
#define IN1 18
#define IN2 5
#define IN3 19
#define IN4 23
#define ENA 16
#define ENB 17

// ================ MPU6050 ======================
#define MPU_ADDR 0x68
#define SDA_PIN 21
#define SCL_PIN 22

// ================ GPS ==========================
#define GPS_RX 27
#define GPS_TX 26

HardwareSerial GPSSerial(2);
TinyGPSPlus gps;

// ================ DEFAULT LOCATION =============
const double DEFAULT_LATITUDE = 16.4992;
const double DEFAULT_LONGITUDE = 80.4991;

double latitude = DEFAULT_LATITUDE;
double longitude = DEFAULT_LONGITUDE;
bool gpsValid = false;
bool usingDefaultLocation = true;

// ================ SENSOR DATA ==================
float ax = 0, ay = 0, az = 1;
float vibration = 0;

String severity = "NORMAL";
bool mpuOK = false;

unsigned long lastSend = 0;
unsigned long lastPrint = 0;

const unsigned long SEND_INTERVAL_MS = 1000;

// Adjust these thresholds after observing vibration data
const float MODERATE_THRESHOLD = 0.20;
const float SEVERE_THRESHOLD = 0.60;

// ================ MOTOR CONTROL ================
void moveForward() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
  digitalWrite(ENA, HIGH);
  digitalWrite(ENB, HIGH);
}

void stopMotors() {
  digitalWrite(ENA, LOW);
  digitalWrite(ENB, LOW);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
}

// ================ MPU REGISTER HELPERS =========
bool writeMPU(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool readMPUBytes(uint8_t reg, uint8_t count, uint8_t* data) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  uint8_t received = Wire.requestFrom(
    (uint8_t)MPU_ADDR, count, (bool)true
  );

  if (received != count) {
    return false;
  }

  for (uint8_t i = 0; i < count; i++) {
    data[i] = Wire.read();
  }

  return true;
}

bool initMPU() {
  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) {
    return false;
  }

  // Wake MPU6050
  if (!writeMPU(0x6B, 0x00)) return false;

  // Accelerometer range: +/- 2 g
  if (!writeMPU(0x1C, 0x00)) return false;

  // Digital low-pass filter
  if (!writeMPU(0x1A, 0x03)) return false;

  delay(100);
  return true;
}

bool readMPU() {
  uint8_t data[6];

  if (!readMPUBytes(0x3B, 6, data)) {
    mpuOK = false;
    return false;
  }

  int16_t rawX = (int16_t)((data[0] << 8) | data[1]);
  int16_t rawY = (int16_t)((data[2] << 8) | data[3]);
  int16_t rawZ = (int16_t)((data[4] << 8) | data[5]);

  // +/-2 g range: 16384 LSB per g
  ax = rawX / 16384.0f;
  ay = rawY / 16384.0f;
  az = rawZ / 16384.0f;

  // Dynamic acceleration estimate after removing gravity magnitude
  float magnitude = sqrtf(ax * ax + ay * ay + az * az);
  vibration = fabsf(magnitude - 1.0f);

  mpuOK = true;
  return true;
}

void classifySeverity() {
  if (!mpuOK) {
    severity = "SENSOR_ERROR";
  } else if (vibration >= SEVERE_THRESHOLD) {
    severity = "SEVERE";
  } else if (vibration >= MODERATE_THRESHOLD) {
    severity = "MODERATE";
  } else {
    severity = "NORMAL";
  }
}

// ================ GPS ==========================
void readGPS() {
  while (GPSSerial.available()) {
    gps.encode(GPSSerial.read());
  }

  if (gps.location.isValid() && gps.location.age() < 5000) {
    latitude = gps.location.lat();
    longitude = gps.location.lng();
    gpsValid = true;
    usingDefaultLocation = false;
  } else {
    latitude = DEFAULT_LATITUDE;
    longitude = DEFAULT_LONGITUDE;
    gpsValid = false;
    usingDefaultLocation = true;
  }
}

// ================ WIFI =========================
void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to Wi-Fi");

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED &&
         millis() - start < 20000) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("Wi-Fi connection failed. Will retry.");
  }
}

// ================ SEND TELEMETRY ===============
void sendTelemetry() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
    if (WiFi.status() != WL_CONNECTED) return;
  }

  String mapURL = "https://www.google.com/maps?q=" +
                  String(latitude, 6) + "," +
                  String(longitude, 6);

  String json = "{";
  json += "\"ax\":" + String(ax, 4) + ",";
  json += "\"ay\":" + String(ay, 4) + ",";
  json += "\"az\":" + String(az, 4) + ",";

  // Both naming styles are included for dashboard compatibility
  json += "\"ax_g\":" + String(ax, 4) + ",";
  json += "\"ay_g\":" + String(ay, 4) + ",";
  json += "\"az_g\":" + String(az, 4) + ",";

  json += "\"vibration\":" + String(vibration, 4) + ",";
  json += "\"vibration_g\":" + String(vibration, 4) + ",";
  json += "\"severity\":\"" + severity + "\",";
  json += "\"mpu_valid\":" + String(mpuOK ? "true" : "false") + ",";
  json += "\"gps_valid\":" + String(gpsValid ? "true" : "false") + ",";
  json += "\"using_default_location\":";
  json += String(usingDefaultLocation ? "true" : "false");
  json += ",";
  json += "\"latitude\":" + String(latitude, 6) + ",";
  json += "\"longitude\":" + String(longitude, 6) + ",";
  json += "\"map_url\":\"" + mapURL + "\",";
  json += "\"robot_ip\":\"" + WiFi.localIP().toString() + "\"";
  json += "}";

  HTTPClient http;
  http.setTimeout(2500);
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");

  int statusCode = http.POST(json);

  Serial.print("POST status: ");
  Serial.println(statusCode);

  if (statusCode > 0) {
    Serial.println(http.getString());
  }

  http.end();
}

// ================ SETUP =========================
void setup() {
  Serial.begin(115200);

  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENA, OUTPUT);
  pinMode(ENB, OUTPUT);

  stopMotors();

  Wire.begin(SDA_PIN, SCL_PIN);
  delay(100);

  mpuOK = initMPU();

  Serial.print("MPU6050: ");
  Serial.println(mpuOK ? "Detected" : "NOT detected");

  GPSSerial.begin(9600, SERIAL_8N1, GPS_RX, GPS_TX);

  connectWiFi();

  Serial.println("Railway monitoring robot ready.");
  Serial.println("Robot will move forward while monitoring.");
}

// ================ LOOP ==========================
void loop() {
  readGPS();

  // Recheck sensor if it was unavailable at startup
  if (!mpuOK) {
    mpuOK = initMPU();
  }

  readMPU();
  classifySeverity();

  // Safety behavior: stop the robot on severe vibration.
  // Moderate vibration is reported but does not automatically stop it.
  if (severity == "SEVERE" || severity == "SENSOR_ERROR") {
    stopMotors();
  } else {
    moveForward();
  }

  if (millis() - lastSend >= SEND_INTERVAL_MS) {
    lastSend = millis();
    sendTelemetry();
  }

  if (millis() - lastPrint >= 1000) {
    lastPrint = millis();

    Serial.printf(
      "Vibration: %.3f g | Severity: %s | GPS: %s | Lat: %.6f | Lon: %.6f\n",
      vibration,
      severity.c_str(),
      gpsValid ? "VALID" : "DEFAULT",
      latitude,
      longitude
    );
  }

  delay(50);
}
