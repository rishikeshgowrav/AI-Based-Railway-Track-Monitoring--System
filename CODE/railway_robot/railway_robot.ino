#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <TinyGPS++.h>
#include <math.h>

// =============== WIFI =================

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

const char* SERVER_URL =
"http://10.161.28.60:5000/api/telemetry";

// =============== MOTOR PINS ===========

#define IN1 18
#define IN2 5
#define IN3 19
#define IN4 23
#define ENA 16
#define ENB 17

// =============== MPU6050 ==============

#define SDA_PIN 21
#define SCL_PIN 22

uint8_t MPU_ADDR = 0;

float ax = 0;
float ay = 0;
float az = 1;

float vibration = 0;

bool mpuOK = false;

String severity = "WAITING";

// =============== GPS ==================

#define GPS_RX 27
#define GPS_TX 26

HardwareSerial GPSSerial(2);

TinyGPSPlus gps;

double latitude = 16.4992;
double longitude = 80.4991;

bool gpsValid = false;

// =============== TIMERS ===============

unsigned long lastSend = 0;
unsigned long lastGPS = 0;
unsigned long lastMPU = 0;
unsigned long lastWiFi = 0;

const unsigned long SEND_INTERVAL = 1000;

// =============== THRESHOLDS ===========

const float MODERATE = 0.20;
const float SEVERE = 0.60;

// =============== MOTORS ===============

void stopMotors() {

  digitalWrite(ENA, LOW);
  digitalWrite(ENB, LOW);

  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);

}

void moveForward() {

  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);

  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);

  digitalWrite(ENA, HIGH);
  digitalWrite(ENB, HIGH);

}

// =============== MPU DETECTION ========

bool detectMPU() {

  uint8_t addresses[] = {0x68, 0x69};

  for (int i = 0; i < 2; i++) {

    Wire.beginTransmission(addresses[i]);

    if (Wire.endTransmission() == 0) {

      MPU_ADDR = addresses[i];

      Serial.print("MPU6050 detected at address: 0x");
      Serial.println(MPU_ADDR, HEX);

      return true;

    }

  }

  Serial.println("MPU6050 NOT FOUND");

  return false;

}

// =============== MPU WRITE ============

bool writeMPU(uint8_t reg, uint8_t value) {

  Wire.beginTransmission(MPU_ADDR);

  Wire.write(reg);
  Wire.write(value);

  return Wire.endTransmission() == 0;

}

// =============== MPU INITIALIZATION ===

bool initMPU() {

  if (!detectMPU()) {
    return false;
  }

  if (!writeMPU(0x6B, 0x00)) {
    return false;
  }

  if (!writeMPU(0x1C, 0x00)) {
    return false;
  }

  if (!writeMPU(0x1A, 0x03)) {
    return false;
  }

  delay(100);

  Serial.println("MPU6050 initialized successfully");

  return true;

}

// =============== MPU READING ==========

bool readMPU() {

  Wire.beginTransmission(MPU_ADDR);

  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  uint8_t received =
  Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)6);

  if (received != 6) {
    return false;
  }

  int16_t rawX = (Wire.read() << 8) | Wire.read();
  int16_t rawY = (Wire.read() << 8) | Wire.read();
  int16_t rawZ = (Wire.read() << 8) | Wire.read();

  ax = rawX / 16384.0;
  ay = rawY / 16384.0;
  az = rawZ / 16384.0;

  float magnitude = sqrt(
    ax * ax +
    ay * ay +
    az * az
  );

  vibration = fabs(magnitude - 1.0);

  return true;

}

// =============== SEVERITY =============

void classifySeverity() {

  if (!mpuOK) {

    severity = "SENSOR_ERROR";

  }

  else if (vibration >= SEVERE) {

    severity = "SEVERE";

  }

  else if (vibration >= MODERATE) {

    severity = "MODERATE";

  }

  else {

    severity = "NORMAL";

  }

}

// =============== GPS ==================

void readGPS() {

  while (GPSSerial.available()) {

    gps.encode(GPSSerial.read());

  }

  if (
    gps.location.isValid() &&
    gps.location.age() < 5000
  ) {

    latitude = gps.location.lat();
    longitude = gps.location.lng();

    gpsValid = true;

  }

  else {

    gpsValid = false;

  }

}

// =============== WIFI =================

void connectWiFi() {

  WiFi.mode(WIFI_STA);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to WiFi");

  unsigned long start = millis();

  while (
    WiFi.status() != WL_CONNECTED &&
    millis() - start < 20000
  ) {

    delay(500);
    Serial.print(".");

  }

  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {

    Serial.println("WiFi CONNECTED");

    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());

  }

  else {

    Serial.println("WiFi connection FAILED");

  }

}

// =============== SEND DATA ============

void sendTelemetry() {

  if (WiFi.status() != WL_CONNECTED) {

    if (millis() - lastWiFi >= 5000) {

      lastWiFi = millis();

      Serial.println("Reconnecting WiFi");

      WiFi.reconnect();

    }

    return;

  }

  String json = "{";

  json += "\"ax\":" + String(ax, 4) + ",";
  json += "\"ay\":" + String(ay, 4) + ",";
  json += "\"az\":" + String(az, 4) + ",";

  json += "\"ax_g\":" + String(ax, 4) + ",";
  json += "\"ay_g\":" + String(ay, 4) + ",";
  json += "\"az_g\":" + String(az, 4) + ",";

  json += "\"vibration\":" + String(vibration, 4) + ",";
  json += "\"vibration_g\":" + String(vibration, 4) + ",";

  json += "\"severity\":\"" + severity + "\",";

  json += "\"mpu_valid\":";
  json += mpuOK ? "true," : "false,";

  json += "\"gps_valid\":";
  json += gpsValid ? "true," : "false,";

  json += "\"using_default_location\":";
  json += gpsValid ? "false," : "true,";

  json += "\"latitude\":" + String(latitude, 6) + ",";
  json += "\"longitude\":" + String(longitude, 6) + ",";

  json += "\"robot_ip\":\"";
  json += WiFi.localIP().toString();
  json += "\"";

  json += "}";

  HTTPClient http;

  http.setTimeout(3000);

  if (!http.begin(SERVER_URL)) {

    Serial.println("HTTP initialization failed");

    return;

  }

  http.addHeader(
    "Content-Type",
    "application/json"
  );

  int response = http.POST(json);

  Serial.print("HTTP Response: ");
  Serial.println(response);

  if (response > 0) {

    Serial.println(http.getString());

  }

  else {

    Serial.print("HTTP Error: ");
    Serial.println(http.errorToString(response));

  }

  http.end();

}

// =============== SETUP ================

void setup() {

  Serial.begin(115200);

  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);

  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);

  pinMode(ENA, OUTPUT);
  pinMode(ENB, OUTPUT);

  stopMotors();

  // Initialize I2C

  Wire.begin(SDA_PIN, SCL_PIN);

  Wire.setClock(100000);

  delay(500);

  // Initialize MPU

  mpuOK = initMPU();

  // Initialize GPS

  GPSSerial.begin(
    9600,
    SERIAL_8N1,
    GPS_RX,
    GPS_TX
  );

  // Connect WiFi

  connectWiFi();

  Serial.println("==============================");

  Serial.println("RAILWAY AI MONITORING ROBOT");

  Serial.println("==============================");

}

// =============== MAIN LOOP ============

void loop() {

  // Read GPS

  readGPS();

  // Read MPU6050

  if (millis() - lastMPU >= 100) {

    lastMPU = millis();

    if (!mpuOK) {

      mpuOK = initMPU();

    }

    if (mpuOK) {

      if (!readMPU()) {

        mpuOK = false;

      }

    }

    classifySeverity();

  }

  // Safety control

  if (
    severity == "SEVERE" ||
    severity == "SENSOR_ERROR"
  ) {

    stopMotors();

  }

  else {

    moveForward();

  }

  // Send telemetry

  if (millis() - lastSend >= SEND_INTERVAL) {

    lastSend = millis();

    sendTelemetry();

  }

  // Serial monitor

  if (millis() - lastGPS >= 1000) {

    lastGPS = millis();

    Serial.println("----------------------------");

    Serial.print("MPU: ");
    Serial.println(mpuOK ? "CONNECTED" : "DISCONNECTED");

    Serial.print("AX: ");
    Serial.println(ax);

    Serial.print("AY: ");
    Serial.println(ay);

    Serial.print("AZ: ");
    Serial.println(az);

    Serial.print("Vibration: ");
    Serial.print(vibration);
    Serial.println(" g");

    Serial.print("Severity: ");
    Serial.println(severity);

    Serial.print("GPS: ");
    Serial.println(gpsValid ? "VALID" : "INVALID");

    Serial.print("Satellites: ");

    Serial.println(
      gps.satellites.isValid()
      ? gps.satellites.value()
      : 0
    );

    Serial.print("Latitude: ");
    Serial.println(latitude, 6);

    Serial.print("Longitude: ");
    Serial.println(longitude, 6);

  }

  delay(20);

}