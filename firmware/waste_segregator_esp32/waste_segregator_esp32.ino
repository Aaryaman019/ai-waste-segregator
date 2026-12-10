/*
  Waste Segregator – ESP32 firmware

  Laptop (vision software) --USB serial 115200--> ESP32
    'P' = plastic, 'N' = non-plastic, 'R' = unsure/reject   (one character per item)
    'G' = start belt, 'S' = stop belt, '+' / '-' = belt faster / slower, 'C' = clear queues

  Belt:  IR1 (camera zone) -> IR2 + Servo 1 (pushes PLASTIC off) -> IR3 + Servo 2 (pushes NON-PLASTIC off) -> reject bin

  Queues (first in, first out):
    queueA  items between IR1 and IR2
    queueB  items between IR2 and IR3
    results results that arrived before their item reached IR1

  Board: ESP32 Dev Module, Arduino-ESP32 core 3.x, library "ESP32Servo".
*/

#include <ESP32Servo.h>

// ---------------- pins ----------------
const int PIN_IR1 = 32;      // TCRT5000 DO, camera zone
const int PIN_IR2 = 33;      // TCRT5000 DO, at servo 1
const int PIN_IR3 = 25;      // TCRT5000 DO, at servo 2
const int PIN_SERVO1 = 18;   // MG996R signal, plastic diverter
const int PIN_SERVO2 = 19;   // MG996R signal, non-plastic diverter
const int PIN_MOTOR_PWM = 26;  // motor driver EN / PWM
const int PIN_MOTOR_IN1 = 27;  // motor driver IN1
const int PIN_MOTOR_IN2 = 14;  // motor driver IN2
const int PIN_LED = 2;         // on-board LED

// ---------------- settings ----------------
const bool IR_ACTIVE_LOW = true;        // TCRT5000 module output goes LOW when an object is seen
const unsigned long IR_STABLE_MS = 20;  // signal must be stable this long to count
const unsigned long IR_REARM_MS = 150;  // sensor must be clear this long before the next item
const int SERVO_REST = 0;               // degrees
const int SERVO_PUSH = 80;              // degrees
const unsigned long PUSH_HOLD_MS = 350; // time the flap stays out
const unsigned long PUSH_DELAY_MS = 120;// delay after IR edge so the item is in front of the flap
int beltDuty = 140;                     // 0-255
const int PWM_FREQ = 1000, PWM_BITS = 8;

// ---------------- FIFO ----------------
struct Item { char res; uint32_t id; };

template <int N>
struct Fifo {
  Item buf[N]; int head = 0, count = 0;
  bool push(Item it) { if (count == N) return false; buf[(head + count) % N] = it; count++; return true; }
  bool pop(Item &it) { if (!count) return false; it = buf[head]; head = (head + 1) % N; count--; return true; }
  bool fillOldestUnknown(char r) {               // give a late result to the oldest item still waiting
    for (int i = 0; i < count; i++) { Item &x = buf[(head + i) % N]; if (x.res == '?') { x.res = r; return true; } }
    return false;
  }
  void clear() { head = count = 0; }
};

Fifo<16> queueA, queueB;
char results[16]; int resHead = 0, resCount = 0;
uint32_t nextId = 1;

// ---------------- IR edge detector ----------------
struct IrSensor {
  int pin; bool armed = true; bool last = false; unsigned long since = 0;
  explicit IrSensor(int p) : pin(p) {}
  bool seen() { bool v = digitalRead(pin); return IR_ACTIVE_LOW ? !v : v; }
  // returns true once when a new object arrives
  bool update(unsigned long now) {
    bool s = seen();
    if (s != last) { last = s; since = now; }
    if (armed && s && now - since >= IR_STABLE_MS) { armed = false; return true; }
    if (!armed && !s && now - since >= IR_REARM_MS) armed = true;
    return false;
  }
};
IrSensor ir1(PIN_IR1), ir2(PIN_IR2), ir3(PIN_IR3);

// ---------------- servo pusher (non-blocking) ----------------
struct Pusher {
  Servo servo; int pin;
  enum State { IDLE, WAIT, OUT } state = IDLE; unsigned long t = 0;
  explicit Pusher(int p) : pin(p) {}
  void begin() { servo.setPeriodHertz(50); servo.attach(pin, 500, 2400); servo.write(SERVO_REST); }
  void trigger(unsigned long now) { if (state == IDLE) { state = WAIT; t = now; } }
  void update(unsigned long now) {
    if (state == WAIT && now - t >= PUSH_DELAY_MS) { servo.write(SERVO_PUSH); state = OUT; t = now; }
    else if (state == OUT && now - t >= PUSH_HOLD_MS) { servo.write(SERVO_REST); state = IDLE; }
  }
};
Pusher pusher1(PIN_SERVO1), pusher2(PIN_SERVO2);

// ---------------- belt ----------------
bool beltOn = false;
void setBelt(bool on) {
  beltOn = on;
  digitalWrite(PIN_MOTOR_IN1, on ? HIGH : LOW);
  digitalWrite(PIN_MOTOR_IN2, LOW);
  ledcWrite(PIN_MOTOR_PWM, on ? beltDuty : 0);
  Serial.printf("BELT %s duty=%d\n", on ? "ON" : "OFF", beltDuty);
}

// ---------------- serial input ----------------
void handleResult(char r) {
  if (queueA.fillOldestUnknown(r)) { Serial.printf("RESULT %c -> item waiting before IR2\n", r); return; }
  if (queueB.fillOldestUnknown(r)) { Serial.printf("RESULT %c -> item between IR2 and IR3 (late)\n", r); return; }
  if (resCount < 16) { results[(resHead + resCount) % 16] = r; resCount++; Serial.printf("RESULT %c stored (no item yet)\n", r); }
}

void readSerial() {
  while (Serial.available()) {
    char c = toupper(Serial.read());
    switch (c) {
      case 'P': case 'N': case 'R': handleResult(c); break;
      case 'G': setBelt(true); break;
      case 'S': setBelt(false); break;
      case '+': beltDuty = min(255, beltDuty + 15); if (beltOn) setBelt(true); break;
      case '-': beltDuty = max(0, beltDuty - 15); if (beltOn) setBelt(true); break;
      case 'C': queueA.clear(); queueB.clear(); resCount = 0; Serial.println("QUEUES CLEARED"); break;
      default: break;  // ignore newlines etc.
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_IR1, INPUT_PULLUP); pinMode(PIN_IR2, INPUT_PULLUP); pinMode(PIN_IR3, INPUT_PULLUP);
  pinMode(PIN_MOTOR_IN1, OUTPUT); pinMode(PIN_MOTOR_IN2, OUTPUT); pinMode(PIN_LED, OUTPUT);
  ledcAttach(PIN_MOTOR_PWM, PWM_FREQ, PWM_BITS);
  ESP32PWM::allocateTimer(1); ESP32PWM::allocateTimer(2);
  pusher1.begin(); pusher2.begin();
  setBelt(false);
  Serial.println("READY: send G to start belt; P/N/R results from laptop");
}

void loop() {
  unsigned long now = millis();
  readSerial();

  // item enters camera zone
  if (ir1.update(now)) {
    Item it{'?', nextId++};
    if (resCount) { it.res = results[resHead]; resHead = (resHead + 1) % 16; resCount--; }
    queueA.push(it);
    Serial.printf("IR1 item %lu (%c)\n", (unsigned long)it.id, it.res);
  }

  // item reaches servo 1
  if (ir2.update(now)) {
    Item it;
    if (queueA.pop(it)) {
      if (it.res == 'P') { pusher1.trigger(now); Serial.printf("IR2 item %lu PLASTIC -> servo 1\n", (unsigned long)it.id); }
      else { queueB.push(it); Serial.printf("IR2 item %lu (%c) passes\n", (unsigned long)it.id, it.res); }
    } else Serial.println("IR2 unknown item (not seen at IR1) passes");
  }

  // item reaches servo 2
  if (ir3.update(now)) {
    Item it;
    if (queueB.pop(it)) {
      if (it.res == 'N') { pusher2.trigger(now); Serial.printf("IR3 item %lu NON-PLASTIC -> servo 2\n", (unsigned long)it.id); }
      else Serial.printf("IR3 item %lu (%c) -> reject bin\n", (unsigned long)it.id, it.res);
    } else Serial.println("IR3 unknown item -> reject bin");
  }

  pusher1.update(now); pusher2.update(now);
  digitalWrite(PIN_LED, (queueA.count + queueB.count) ? HIGH : LOW);
}
