#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#define SCREEN_WIDTH 1280
#define SCREEN_HEIGHT 720
#define ARENA_HALF 10.0f          // half-size of square arena
#define BALL_RADIUS 0.5f
#define PADDLE_LENGTH 4.0f
#define PADDLE_THICKNESS 0.4f
#define PADDLE_HEIGHT 0.8f
#define NUM_PLAYERS 4
#define MAX_BALLS 12
#define GRAVITY 25.0f
#define BALL_BOUNCE 0.75f
#define PADDLE_FRICTION 0.85f
#define MAX_PADDLE_SPEED 14.0f
#define PADDLE_ACCEL 60.0f
#define GAME_DURATION 90.0f
#define BALL_SPAWN_INTERVAL 2.0f
#define BALL_SPAWN_SPEED 14.0f
#define STARTING_SCORE 20
#define WALL_HIT_PENALTY 2
#define PILLAR_RADIUS 0.6f
#define PILLAR_HEIGHT 2.0f
#define DESPAWN_DISTANCE (ARENA_HALF * 3.0f)  // how far past center a ball can go before despawning

#define TEXT_INPUT_MAX 64

#define DEFAULT_PORT 4950
#define MAX_CLIENTS 3          // host + up to 3 clients = 4 players
#define NET_TICK_RATE 30.0f    // state broadcasts per second (host)
#define NET_INPUT_RATE 30.0f   // input sends per second (client)
#define NET_TIMEOUT 10.0f      // seconds before a silent client is dropped
#define MAX_PACKET_SIZE 1024

typedef struct {
    Vector3 position;
    Vector3 velocity;
    bool active;
    Color color;
    int owner;
    bool outsideWall[NUM_PLAYERS];  // tracks whether ball is currently past each wall
} Ball;

typedef struct {
    float offset;          // position along the wall, -1..1 (normalized)
    float velocity;        // offset velocity
    Color color;
    int score;
    bool isAI;
    bool eliminated;       // true when score reaches 0
    float aiTargetOffset;
    float aiReactionTimer;
} Paddle;

typedef enum {
    STATE_PLAYING,
    STATE_GAME_OVER
} GameState;

typedef enum {
    MENU_MAIN,
    MENU_ONLINE,
    MENU_LAN,
    MENU_LAN_HOST,
    MENU_LAN_JOIN,
    MENU_HOST,
    MENU_JOIN,
    MENU_CONNECTING,
    MENU_IN_GAME
} MenuState;

typedef enum {
    MODE_1P,
    MODE_2P,
    MODE_ONLINE
} GameMode;

// Network message types (first field of every packet)
typedef enum {
    MSG_JOIN = 1,        // client -> host: request to join
    MSG_WELCOME,         // host -> client: assigned wall index
    MSG_START,           // host -> client: game starting
    MSG_INPUT,           // client -> host: paddle input (-1, 0, 1)
    MSG_STATE,           // host -> client: full game state snapshot
    MSG_DISCOVER,        // client -> broadcast: looking for a LAN host
    MSG_DISCOVER_REPLY   // host -> client: "I'm here"
} MsgType;

typedef struct {
    int32_t type;
    int32_t wall;
} WelcomePacket;

typedef struct {
    int32_t type;
    float input;
} InputPacket;

typedef struct {
    int32_t type;
    float timeRemaining;
    int32_t winner;
    int32_t gameState;
    float paddleOffset[NUM_PLAYERS];
    int32_t paddleScore[NUM_PLAYERS];
    int32_t paddleEliminated[NUM_PLAYERS];
    float ballPos[MAX_BALLS][3];
    float ballVel[MAX_BALLS][3];
    int32_t ballActive[MAX_BALLS];
} StatePacket;

typedef struct {
    struct sockaddr_in addr;
    int wall;
    float input;
    float lastSeen;
    bool active;
} NetClient;

static Ball balls[MAX_BALLS];
static Paddle paddles[NUM_PLAYERS];
static GameState gameState = STATE_PLAYING;
static int winner = -1;
static float gameOverTimer = 0.0f;
static float timeRemaining = GAME_DURATION;
static float ballSpawnTimer = 0.0f;
static Camera3D camera;

// Menu / mode state
static MenuState menuState = MENU_MAIN;
static GameMode gameMode = MODE_1P;
static int menuSelection = 0;
static char ipInput[TEXT_INPUT_MAX] = "127.0.0.1";
static char portInput[TEXT_INPUT_MAX] = "4950";
static int textField = 0; // 0 = ip, 1 = port

// Networking state
static bool isHost = false;
static bool isClient = false;
static int netSocket = -1;
static NetClient clients[MAX_CLIENTS];
static int numClients = 0;
static int myWall = -1;              // wall this machine controls (host or client)
static float netTimer = 0.0f;
static float netClock = 0.0f;        // monotonic-ish clock for timeouts
static char statusMessage[128] = "";
static float statusTimer = 0.0f;
static char lanHostIp[64] = "";      // host's LAN IP, shown in LAN host screen
static char discoveredIp[64] = "";   // IP found by LAN discovery
static float discoverTimer = 0.0f;
static bool lanDiscoveryActive = false;

// Per-player input source: -1 = AI, 0 = local human, 1..N = network client index
static int playerInputSource[NUM_PLAYERS];
static float localInput = 0.0f;
static float localInput2 = 0.0f;

static const Color playerColors[NUM_PLAYERS] = {
    {230, 41, 55, 255},    // Red
    {0, 121, 241, 255},    // Blue
    {0, 228, 48, 255},     // Green
    {255, 161, 0, 255}     // Orange
};

// Wall index: 0 = +Z (south), 1 = -X (west), 2 = -Z (north), 3 = +X (east)
// Each player defends one wall. Paddle slides along the wall.

// Get the outward normal of a wall (pointing away from arena center)
static Vector3 WallNormal(int wall) {
    switch (wall) {
        case 0: return (Vector3){ 0.0f, 0.0f, 1.0f };
        case 1: return (Vector3){ -1.0f, 0.0f, 0.0f };
        case 2: return (Vector3){ 0.0f, 0.0f, -1.0f };
        case 3: return (Vector3){ 1.0f, 0.0f, 0.0f };
    }
    return (Vector3){ 0.0f, 0.0f, 1.0f };
}

// Get the tangent direction along a wall (for paddle sliding)
static Vector3 WallTangent(int wall) {
    switch (wall) {
        case 0: return (Vector3){ 1.0f, 0.0f, 0.0f };
        case 1: return (Vector3){ 0.0f, 0.0f, 1.0f };
        case 2: return (Vector3){ 1.0f, 0.0f, 0.0f };
        case 3: return (Vector3){ 0.0f, 0.0f, 1.0f };
    }
    return (Vector3){ 1.0f, 0.0f, 0.0f };
}

// Get the center position of a wall
static Vector3 WallCenter(int wall) {
    Vector3 n = WallNormal(wall);
    return (Vector3){ n.x * ARENA_HALF, 0.0f, n.z * ARENA_HALF };
}

// Get paddle world position from wall + offset
static Vector3 PaddlePosition(int player) {
    Vector3 center = WallCenter(player);
    Vector3 tangent = WallTangent(player);
    Vector3 normal = WallNormal(player);
    // Paddle sits slightly inside the wall
    Vector3 pos = Vector3Add(center, Vector3Scale(tangent, paddles[player].offset * (ARENA_HALF - PADDLE_LENGTH * 0.5f)));
    pos = Vector3Subtract(pos, Vector3Scale(normal, PADDLE_THICKNESS * 0.5f + 0.1f));
    pos.y = PADDLE_HEIGHT * 0.5f;
    return pos;
}

static void InitPaddles(void) {
    for (int i = 0; i < NUM_PLAYERS; i++) {
        paddles[i].offset = 0.0f;
        paddles[i].velocity = 0.0f;
        paddles[i].color = playerColors[i];
        paddles[i].score = STARTING_SCORE;
        paddles[i].isAI = true;
        paddles[i].eliminated = false;
        paddles[i].aiTargetOffset = 0.0f;
        paddles[i].aiReactionTimer = 0.0f;
        playerInputSource[i] = -1;
    }

    if (gameMode == MODE_1P) {
        paddles[0].isAI = false;
        playerInputSource[0] = 0;
    } else if (gameMode == MODE_2P) {
        paddles[0].isAI = false;
        playerInputSource[0] = 0;
        paddles[2].isAI = false;
        playerInputSource[2] = 0;
    } else if (gameMode == MODE_ONLINE) {
        if (myWall >= 0 && myWall < NUM_PLAYERS) {
            paddles[myWall].isAI = false;
            playerInputSource[myWall] = 0;
        }
        if (isHost) {
            for (int c = 0; c < numClients; c++) {
                if (!clients[c].active) continue;
                int w = clients[c].wall;
                if (w >= 0 && w < NUM_PLAYERS) {
                    paddles[w].isAI = false;
                    playerInputSource[w] = c + 1;
                }
            }
        }
    }
}

static void SpawnBall(void) {
    // Find a free slot
    int slot = -1;
    for (int i = 0; i < MAX_BALLS; i++) {
        if (!balls[i].active) { slot = i; break; }
    }
    if (slot < 0) return;

    // Spawn near center with random direction
    float angle = (float)(rand() % 360) * DEG2RAD;
    balls[slot].position = (Vector3){ 0.0f, BALL_RADIUS + 0.5f, 0.0f };
    balls[slot].velocity = (Vector3){
        cosf(angle) * BALL_SPAWN_SPEED,
        2.0f,
        sinf(angle) * BALL_SPAWN_SPEED
    };
    balls[slot].active = true;
    balls[slot].color = (Color){ 240, 240, 240, 255 };
    balls[slot].owner = -1;
    for (int w = 0; w < NUM_PLAYERS; w++) balls[slot].outsideWall[w] = false;
}

static void InitBalls(void) {
    for (int i = 0; i < MAX_BALLS; i++) {
        balls[i].active = false;
        balls[i].owner = -1;
        balls[i].color = (Color){ 240, 240, 240, 255 };
    }
    // Start with a couple of balls
    SpawnBall();
    SpawnBall();
}

static void ResetGame(void) {
    InitPaddles();
    InitBalls();
    gameState = STATE_PLAYING;
    winner = -1;
    gameOverTimer = 0.0f;
    timeRemaining = GAME_DURATION;
    ballSpawnTimer = 0.0f;
}

static void InitCamera(void) {
    camera.position = (Vector3){ 0.0f, 20.0f, 16.0f };
    camera.target = (Vector3){ 0.0f, 0.0f, 0.0f };
    camera.up = (Vector3){ 0.0f, 1.0f, 0.0f };
    camera.fovy = 55.0f;
    camera.projection = CAMERA_PERSPECTIVE;
}

// Update paddle based on input or AI
static void UpdatePaddle(int i, float dt) {
    Paddle *p = &paddles[i];
    float input = 0.0f;

    // Eliminated players stop moving
    if (p->eliminated) {
        p->velocity = 0.0f;
        return;
    }

    if (!p->isAI) {
        int src = playerInputSource[i];
        if (src == 0) {
            if (gameMode == MODE_2P && i == 2) {
                input = localInput2;
            } else {
                input = localInput;
            }
        } else if (src >= 1 && src - 1 < MAX_CLIENTS) {
            input = clients[src - 1].input;
        }
        // Clamp network/local input defensively
        if (input > 1.0f) input = 1.0f;
        if (input < -1.0f) input = -1.0f;
    } else {
        // AI: predict where incoming balls will cross our wall
        p->aiReactionTimer -= dt;
        if (p->aiReactionTimer <= 0.0f) {
            p->aiReactionTimer = 0.05f;
            Vector3 normal = WallNormal(i);
            Vector3 tangent = WallTangent(i);
            float bestTime = 1e9f;
            float bestOffset = p->offset;
            for (int b = 0; b < MAX_BALLS; b++) {
                if (!balls[b].active) continue;
                // Only react to balls moving toward our wall
                float vn = Vector3DotProduct(balls[b].velocity, normal);
                if (vn <= 0.0f) continue;
                // Time to reach wall
                float distToWall = ARENA_HALF - Vector3DotProduct(balls[b].position, normal);
                float t = distToWall / vn;
                if (t < 0.0f || t > 2.0f) continue;
                // Predicted position along tangent
                Vector3 predicted = Vector3Add(balls[b].position, Vector3Scale(balls[b].velocity, t));
                float along = Vector3DotProduct(predicted, tangent);
                float offset = along / (ARENA_HALF - PADDLE_LENGTH * 0.5f);
                if (offset < -1.0f) offset = -1.0f;
                if (offset > 1.0f) offset = 1.0f;
                if (t < bestTime) {
                    bestTime = t;
                    bestOffset = offset;
                }
            }
            p->aiTargetOffset = bestOffset;
        }
        float diff = p->aiTargetOffset - p->offset;
        if (fabsf(diff) > 0.03f) {
            input = (diff > 0.0f) ? 1.0f : -1.0f;
        }
    }

    // Apply acceleration
    p->velocity += input * PADDLE_ACCEL * dt;
    p->velocity *= PADDLE_FRICTION;
    if (p->velocity > MAX_PADDLE_SPEED) p->velocity = MAX_PADDLE_SPEED;
    if (p->velocity < -MAX_PADDLE_SPEED) p->velocity = -MAX_PADDLE_SPEED;

    p->offset += p->velocity * dt;
    if (p->offset > 1.0f) { p->offset = 1.0f; p->velocity = 0.0f; }
    if (p->offset < -1.0f) { p->offset = -1.0f; p->velocity = 0.0f; }
}

// Check collision between ball and a player's paddle
static void CheckPaddleCollision(Ball *ball, int player) {
    Paddle *paddle = &paddles[player];
    Vector3 paddlePos = PaddlePosition(player);
    Vector3 tangent = WallTangent(player);
    Vector3 normal = WallNormal(player);

    Vector3 toBall = Vector3Subtract(ball->position, paddlePos);
    float along = Vector3DotProduct(toBall, tangent);
    float inward = Vector3DotProduct(toBall, normal);
    float height = toBall.y;

    if (fabsf(along) < PADDLE_LENGTH * 0.5f + BALL_RADIUS &&
        fabsf(inward) < PADDLE_THICKNESS * 0.5f + BALL_RADIUS &&
        fabsf(height) < PADDLE_HEIGHT * 0.5f + BALL_RADIUS) {

        // Push ball out along the inward normal (toward arena center)
        Vector3 inwardNormal = Vector3Negate(normal);
        float penetration = (PADDLE_THICKNESS * 0.5f + BALL_RADIUS) - fabsf(inward);
        if (inward > 0.0f) {
            ball->position = Vector3Add(ball->position, Vector3Scale(inwardNormal, penetration));
        } else {
            ball->position = Vector3Subtract(ball->position, Vector3Scale(inwardNormal, penetration));
        }

        // Reflect velocity if moving toward paddle
        float vn = Vector3DotProduct(ball->velocity, inwardNormal);
        if (vn < 0.0f) {
            ball->velocity = Vector3Subtract(ball->velocity, Vector3Scale(inwardNormal, 2.0f * vn));
            // Add paddle velocity influence along tangent - moving paddle speeds up ball
            ball->velocity = Vector3Add(ball->velocity, Vector3Scale(tangent, paddle->velocity * 1.2f));
            // Boost speed
            float speed = Vector3Length(ball->velocity);
            if (speed < 12.0f) {
                ball->velocity = Vector3Scale(Vector3Normalize(ball->velocity), 12.0f);
            }
            ball->velocity.y = fmaxf(ball->velocity.y, 3.0f);
        }
    }
}

static void UpdateBall(Ball *ball, float dt) {
    if (!ball->active) return;

    // Gravity
    ball->velocity.y -= GRAVITY * dt;

    // Integrate
    ball->position = Vector3Add(ball->position, Vector3Scale(ball->velocity, dt));

    // Floor bounce
    if (ball->position.y < BALL_RADIUS) {
        ball->position.y = BALL_RADIUS;
        if (ball->velocity.y < 0.0f) {
            ball->velocity.y = -ball->velocity.y * BALL_BOUNCE;
            if (fabsf(ball->velocity.y) < 1.0f) ball->velocity.y = 0.0f;
        }
        ball->velocity.x *= 0.995f;
        ball->velocity.z *= 0.995f;
    }

    // Paddle collisions (check before walls so paddle can save)
    for (int i = 0; i < NUM_PLAYERS; i++) {
        CheckPaddleCollision(ball, i);
    }

    // Wall crossings - if ball passes a wall, that wall's owner loses a point.
    // The ball is NOT reflected; it keeps flying and will despawn once off screen.
    // Exception: once a player is eliminated, their wall becomes solid and reflects.
    for (int w = 0; w < NUM_PLAYERS; w++) {
        Vector3 normal = WallNormal(w);
        float dist = Vector3DotProduct(ball->position, normal);
        bool nowOutside = (dist > ARENA_HALF - BALL_RADIUS);

        if (paddles[w].eliminated) {
            // Solid wall: reflect the ball back inside
            if (nowOutside) {
                float penetration = dist - (ARENA_HALF - BALL_RADIUS);
                ball->position = Vector3Subtract(ball->position, Vector3Scale(normal, penetration));
                float vn = Vector3DotProduct(ball->velocity, normal);
                if (vn > 0.0f) {
                    ball->velocity = Vector3Subtract(ball->velocity, Vector3Scale(normal, 2.0f * vn));
                    ball->velocity = Vector3Scale(ball->velocity, 0.9f);
                }
            }
            ball->outsideWall[w] = false;
            continue;
        }

        // Only penalize on the frame the ball crosses the wall
        if (nowOutside && !ball->outsideWall[w]) {
            paddles[w].score -= WALL_HIT_PENALTY;
            if (paddles[w].score <= 0) {
                paddles[w].score = 0;
                paddles[w].eliminated = true;
            }
        }
        ball->outsideWall[w] = nowOutside;
    }

    // Despawn once the ball has flown far enough past the arena (off screen)
    if (fabsf(ball->position.x) > DESPAWN_DISTANCE ||
        fabsf(ball->position.z) > DESPAWN_DISTANCE ||
        ball->position.y < -DESPAWN_DISTANCE) {
        ball->active = false;
    }

    // Ball-ball collisions
    for (int i = 0; i < MAX_BALLS; i++) {
        if (&balls[i] == ball || !balls[i].active) continue;
        Vector3 diff = Vector3Subtract(ball->position, balls[i].position);
        float dist = Vector3Length(diff);
        if (dist < BALL_RADIUS * 2.0f && dist > 0.0001f) {
            Vector3 normal = Vector3Scale(diff, 1.0f / dist);
            float overlap = BALL_RADIUS * 2.0f - dist;
            ball->position = Vector3Add(ball->position, Vector3Scale(normal, overlap * 0.5f));
            balls[i].position = Vector3Subtract(balls[i].position, Vector3Scale(normal, overlap * 0.5f));

            Vector3 relVel = Vector3Subtract(ball->velocity, balls[i].velocity);
            float vn = Vector3DotProduct(relVel, normal);
            if (vn < 0.0f) {
                Vector3 impulse = Vector3Scale(normal, vn * 0.9f);
                ball->velocity = Vector3Subtract(ball->velocity, impulse);
                balls[i].velocity = Vector3Add(balls[i].velocity, impulse);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Networking (UDP, BSD sockets)
// ---------------------------------------------------------------------------

static void SetStatus(const char *msg) {
    snprintf(statusMessage, sizeof(statusMessage), "%s", msg);
    statusTimer = 3.0f;
}

static void CloseNetworking(void) {
    if (netSocket >= 0) {
        close(netSocket);
        netSocket = -1;
    }
    for (int i = 0; i < MAX_CLIENTS; i++) {
        clients[i].active = false;
    }
    numClients = 0;
    isHost = false;
    isClient = false;
    myWall = -1;
}

static bool SetNonBlocking(int sock) {
    int flags = fcntl(sock, F_GETFL, 0);
    if (flags < 0) return false;
    return fcntl(sock, F_SETFL, flags | O_NONBLOCK) == 0;
}

// Find this machine's LAN IP by opening a UDP socket to a public address
// (no packets are actually sent) and reading back the chosen local address.
static void DetectLanIp(void) {
    lanHostIp[0] = '\0';
    int s = socket(AF_INET, SOCK_DGRAM, 0);
    if (s < 0) return;
    struct sockaddr_in probe;
    memset(&probe, 0, sizeof(probe));
    probe.sin_family = AF_INET;
    probe.sin_port = htons(53);
    inet_pton(AF_INET, "8.8.8.8", &probe.sin_addr);
    if (connect(s, (struct sockaddr *)&probe, sizeof(probe)) == 0) {
        struct sockaddr_in local;
        socklen_t len = sizeof(local);
        if (getsockname(s, (struct sockaddr *)&local, &len) == 0) {
            inet_ntop(AF_INET, &local.sin_addr, lanHostIp, sizeof(lanHostIp));
        }
    }
    close(s);
}

static bool StartHosting(int port) {
    CloseNetworking();
    netSocket = socket(AF_INET, SOCK_DGRAM, 0);
    if (netSocket < 0) {
        SetStatus("Failed to create socket");
        return false;
    }
    int yes = 1;
    setsockopt(netSocket, SOL_SOCKET, SO_BROADCAST, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);

    if (bind(netSocket, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        SetStatus("Failed to bind port");
        close(netSocket);
        netSocket = -1;
        return false;
    }
    if (!SetNonBlocking(netSocket)) {
        SetStatus("Failed to set non-blocking");
        close(netSocket);
        netSocket = -1;
        return false;
    }
    isHost = true;
    isClient = false;
    numClients = 0;
    for (int i = 0; i < MAX_CLIENTS; i++) clients[i].active = false;
    DetectLanIp();
    SetStatus("Hosting - waiting for players");
    return true;
}

static bool StartJoining(const char *ip, int port) {
    CloseNetworking();
    netSocket = socket(AF_INET, SOCK_DGRAM, 0);
    if (netSocket < 0) {
        SetStatus("Failed to create socket");
        return false;
    }
    int yes = 1;
    setsockopt(netSocket, SOL_SOCKET, SO_BROADCAST, &yes, sizeof(yes));
    if (!SetNonBlocking(netSocket)) {
        SetStatus("Failed to set non-blocking");
        close(netSocket);
        netSocket = -1;
        return false;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, ip, &addr.sin_addr) != 1) {
        SetStatus("Invalid IP address");
        close(netSocket);
        netSocket = -1;
        return false;
    }
    if (connect(netSocket, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        SetStatus("Failed to connect");
        close(netSocket);
        netSocket = -1;
        return false;
    }
    isClient = true;
    isHost = false;
    myWall = -1;
    SetStatus("Connecting...");
    return true;
}

// LAN discovery: broadcast MSG_DISCOVER on the given port and wait for a reply.
// Returns true and fills discoveredIp when a host responds.
static bool DiscoverLanHost(int port, float dt) {
    if (!lanDiscoveryActive) {
        // Open a temporary broadcast socket
        CloseNetworking();
        netSocket = socket(AF_INET, SOCK_DGRAM, 0);
        if (netSocket < 0) {
            SetStatus("Failed to create socket");
            return false;
        }
        int yes = 1;
        setsockopt(netSocket, SOL_SOCKET, SO_BROADCAST, &yes, sizeof(yes));
        setsockopt(netSocket, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (!SetNonBlocking(netSocket)) {
            SetStatus("Failed to set non-blocking");
            close(netSocket);
            netSocket = -1;
            return false;
        }
        lanDiscoveryActive = true;
        discoverTimer = 0.0f;
        discoveredIp[0] = '\0';
        SetStatus("Searching for LAN host...");
    }

    discoverTimer -= dt;
    if (discoverTimer <= 0.0f) {
        discoverTimer = 0.5f;
        int32_t msg = MSG_DISCOVER;
        struct sockaddr_in bcast;
        memset(&bcast, 0, sizeof(bcast));
        bcast.sin_family = AF_INET;
        bcast.sin_port = htons((uint16_t)port);
        bcast.sin_addr.s_addr = INADDR_BROADCAST;
        sendto(netSocket, &msg, sizeof(msg), 0,
               (struct sockaddr *)&bcast, sizeof(bcast));
        // Also probe loopback so same-machine testing works
        struct sockaddr_in loop;
        memset(&loop, 0, sizeof(loop));
        loop.sin_family = AF_INET;
        loop.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, "127.0.0.1", &loop.sin_addr);
        sendto(netSocket, &msg, sizeof(msg), 0,
               (struct sockaddr *)&loop, sizeof(loop));
    }

    // Listen for a reply
    for (int iter = 0; iter < 16; iter++) {
        uint8_t buf[MAX_PACKET_SIZE];
        struct sockaddr_in from;
        socklen_t fromLen = sizeof(from);
        int n = recvfrom(netSocket, buf, sizeof(buf), 0,
                         (struct sockaddr *)&from, &fromLen);
        if (n < 0) break;
        if (n != (int)sizeof(int32_t)) continue;
        int32_t type;
        memcpy(&type, buf, sizeof(type));
        if (type == MSG_DISCOVER_REPLY) {
            inet_ntop(AF_INET, &from.sin_addr, discoveredIp, sizeof(discoveredIp));
            lanDiscoveryActive = false;
            CloseNetworking();
            return true;
        }
    }
    return false;
}

// Assign random walls to host + clients.
static void AssignWalls(void) {
    int walls[NUM_PLAYERS] = { 0, 1, 2, 3 };
    for (int i = NUM_PLAYERS - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = walls[i]; walls[i] = walls[j]; walls[j] = tmp;
    }
    myWall = walls[0];
    int wi = 1;
    for (int c = 0; c < MAX_CLIENTS; c++) {
        if (!clients[c].active) continue;
        clients[c].wall = walls[wi++];
        WelcomePacket wp = { MSG_WELCOME, clients[c].wall };
        sendto(netSocket, &wp, sizeof(wp), 0,
               (struct sockaddr *)&clients[c].addr, sizeof(clients[c].addr));
    }
}

static int FindClient(const struct sockaddr_in *addr) {
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (!clients[i].active) continue;
        if (clients[i].addr.sin_addr.s_addr == addr->sin_addr.s_addr &&
            clients[i].addr.sin_port == addr->sin_port) {
            return i;
        }
    }
    return -1;
}

// Host: receive packets, accept joins, read inputs, drop timed-out clients.
static void HostPollNetwork(float dt) {
    netClock += dt;

    // Drain all pending packets
    for (int iter = 0; iter < 64; iter++) {
        uint8_t buf[MAX_PACKET_SIZE];
        struct sockaddr_in from;
        socklen_t fromLen = sizeof(from);
        int n = recvfrom(netSocket, buf, sizeof(buf), 0,
                         (struct sockaddr *)&from, &fromLen);
        if (n < 0) break; // EWOULDBLOCK or error

        if (n < (int)sizeof(int32_t)) continue; // too small to have a type
        int32_t type;
        memcpy(&type, buf, sizeof(type));

        if (type == MSG_DISCOVER) {
            if (n != (int)sizeof(int32_t)) continue;
            int32_t reply = MSG_DISCOVER_REPLY;
            sendto(netSocket, &reply, sizeof(reply), 0,
                   (struct sockaddr *)&from, sizeof(from));
        } else if (type == MSG_JOIN) {
            if (n != (int)sizeof(int32_t)) continue; // malformed
            if (FindClient(&from) >= 0) continue;    // already joined
            // Find a free slot
            int slot = -1;
            for (int i = 0; i < MAX_CLIENTS; i++) {
                if (!clients[i].active) { slot = i; break; }
            }
            if (slot < 0) continue; // full; ignore
            clients[slot].addr = from;
            clients[slot].wall = -1;
            clients[slot].input = 0.0f;
            clients[slot].lastSeen = netClock;
            clients[slot].active = true;
            numClients++;
            SetStatus("Player joined");
        } else if (type == MSG_INPUT) {
            if (n != (int)sizeof(InputPacket)) continue; // malformed
            int idx = FindClient(&from);
            if (idx < 0) continue; // unknown sender; ignore
            InputPacket ip;
            memcpy(&ip, buf, sizeof(ip));
            float v = ip.input;
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            if (v != v) v = 0.0f; // NaN guard
            clients[idx].input = v;
            clients[idx].lastSeen = netClock;
        }
        // Unknown types are silently dropped.
    }

    // Drop timed-out clients
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (clients[i].active && netClock - clients[i].lastSeen > NET_TIMEOUT) {
            clients[i].active = false;
            numClients--;
            SetStatus("Player timed out");
        }
    }
}

// Host: broadcast full state to all clients.
static void HostBroadcastState(void) {
    StatePacket sp;
    memset(&sp, 0, sizeof(sp));
    sp.type = MSG_STATE;
    sp.timeRemaining = timeRemaining;
    sp.winner = winner;
    sp.gameState = (int)gameState;
    for (int i = 0; i < NUM_PLAYERS; i++) {
        sp.paddleOffset[i] = paddles[i].offset;
        sp.paddleScore[i] = paddles[i].score;
        sp.paddleEliminated[i] = paddles[i].eliminated ? 1 : 0;
    }
    for (int b = 0; b < MAX_BALLS; b++) {
        sp.ballPos[b][0] = balls[b].position.x;
        sp.ballPos[b][1] = balls[b].position.y;
        sp.ballPos[b][2] = balls[b].position.z;
        sp.ballVel[b][0] = balls[b].velocity.x;
        sp.ballVel[b][1] = balls[b].velocity.y;
        sp.ballVel[b][2] = balls[b].velocity.z;
        sp.ballActive[b] = balls[b].active ? 1 : 0;
    }
    for (int c = 0; c < MAX_CLIENTS; c++) {
        if (!clients[c].active) continue;
        sendto(netSocket, &sp, sizeof(sp), 0,
               (struct sockaddr *)&clients[c].addr, sizeof(clients[c].addr));
    }
}

// Client: send local input, receive state.
static void ClientPollNetwork(float dt) {
    if (netSocket < 0) return;
    netClock += dt;

    InputPacket ip = { MSG_INPUT, localInput };
    send(netSocket, &ip, sizeof(ip), 0);

    for (int iter = 0; iter < 64; iter++) {
        uint8_t buf[MAX_PACKET_SIZE];
        int n = recv(netSocket, buf, sizeof(buf), 0);
        if (n < 0) break;
        if (n < (int)sizeof(int32_t)) continue;
        int32_t type;
        memcpy(&type, buf, sizeof(type));

        if (type == MSG_WELCOME) {
            if (n != (int)sizeof(WelcomePacket)) continue;
            WelcomePacket wp;
            memcpy(&wp, buf, sizeof(wp));
            if (wp.wall < 0 || wp.wall >= NUM_PLAYERS) continue;
            myWall = wp.wall;
            gameMode = MODE_ONLINE;
            ResetGame();
            menuState = MENU_IN_GAME;
        } else if (type == MSG_START) {
            if (n != (int)sizeof(int32_t)) continue;
            gameMode = MODE_ONLINE;
            ResetGame();
            menuState = MENU_IN_GAME;
        } else if (type == MSG_STATE) {
            if (n != (int)sizeof(StatePacket)) continue;
            StatePacket sp;
            memcpy(&sp, buf, sizeof(sp));
            timeRemaining = sp.timeRemaining;
            winner = sp.winner;
            if (sp.gameState == STATE_PLAYING || sp.gameState == STATE_GAME_OVER) {
                gameState = (GameState)sp.gameState;
            }
            for (int i = 0; i < NUM_PLAYERS; i++) {
                paddles[i].offset = sp.paddleOffset[i];
                paddles[i].score = sp.paddleScore[i];
                paddles[i].eliminated = sp.paddleEliminated[i] != 0;
            }
            for (int b = 0; b < MAX_BALLS; b++) {
                balls[b].position = (Vector3){ sp.ballPos[b][0], sp.ballPos[b][1], sp.ballPos[b][2] };
                balls[b].velocity = (Vector3){ sp.ballVel[b][0], sp.ballVel[b][1], sp.ballVel[b][2] };
                balls[b].active = sp.ballActive[b] != 0;
                balls[b].color = (Color){ 240, 240, 240, 255 };
            }
        }
    }
}

static void CheckWinCondition(void) {
    // Count remaining (non-eliminated) players
    int alive = 0;
    int lastAlive = -1;
    for (int i = 0; i < NUM_PLAYERS; i++) {
        if (!paddles[i].eliminated) {
            alive++;
            lastAlive = i;
        }
    }

    // Game ends when timer runs out or only one player remains
    if (timeRemaining <= 0.0f || alive <= 1) {
        gameState = STATE_GAME_OVER;
        if (alive == 1) {
            winner = lastAlive;
        } else {
            // Highest score wins
            winner = 0;
            for (int i = 1; i < NUM_PLAYERS; i++) {
                if (paddles[i].score > paddles[winner].score) winner = i;
            }
        }
        gameOverTimer = 0.0f;
    }
}

static void DrawArena(void) {
    // Floor
    DrawPlane((Vector3){0, 0, 0}, (Vector2){ ARENA_HALF * 2.0f, ARENA_HALF * 2.0f }, (Color){40, 40, 50, 255});

    // Center circle
    DrawCircle3D((Vector3){0, 0.02f, 0}, 2.0f, (Vector3){1, 0, 0}, 90.0f, (Color){80, 80, 100, 255});

    // Walls (one per player, colored)
    for (int i = 0; i < NUM_PLAYERS; i++) {
        Vector3 center = WallCenter(i);
        Vector3 normal = WallNormal(i);
        Vector3 tangent = WallTangent(i);
        Vector3 size;
        if (fabsf(normal.x) > 0.5f) {
            size = (Vector3){ 0.2f, 1.5f, ARENA_HALF * 2.0f };
        } else {
            size = (Vector3){ ARENA_HALF * 2.0f, 1.5f, 0.2f };
        }
        Vector3 wallPos = Vector3Add(center, (Vector3){ 0, 0.75f, 0 });
        // Eliminated players' walls become solid reflectors
        float wallAlpha = paddles[i].eliminated ? 0.9f : 0.4f;
        DrawCube(wallPos, size.x, size.y, size.z, Fade(playerColors[i], wallAlpha));
        DrawCubeWires(wallPos, size.x, size.y, size.z, playerColors[i]);
        (void)tangent;
    }

    // Round pillars at the four corners
    for (int cx = -1; cx <= 1; cx += 2) {
        for (int cz = -1; cz <= 1; cz += 2) {
            Vector3 pillarPos = (Vector3){ cx * ARENA_HALF, PILLAR_HEIGHT * 0.5f, cz * ARENA_HALF };
            DrawCylinder(pillarPos, PILLAR_RADIUS, PILLAR_RADIUS, PILLAR_HEIGHT, 16, (Color){120, 120, 140, 255});
            DrawCylinderWires(pillarPos, PILLAR_RADIUS, PILLAR_RADIUS, PILLAR_HEIGHT, 16, (Color){200, 200, 220, 255});
        }
    }
}

static void DrawPaddle(int player) {
    Paddle *paddle = &paddles[player];
    Vector3 center = PaddlePosition(player);
    Vector3 normal = WallNormal(player);

    // Draw as a rounded capsule: a thick cylinder with sphere caps
    Color col = paddle->eliminated ? Fade(paddle->color, 0.3f) : paddle->color;
    float radius = PADDLE_HEIGHT * 0.5f;   // round cross-section
    float halfLen = PADDLE_LENGTH * 0.5f - radius;

    if (fabsf(normal.x) > 0.5f) {
        // Paddle runs along Z axis
        Vector3 top = Vector3Add(center, (Vector3){ 0, 0, halfLen });
        Vector3 bot = Vector3Subtract(center, (Vector3){ 0, 0, halfLen });
        DrawCylinderEx(top, bot, radius, radius, 16, col);
        DrawSphere(top, radius, col);
        DrawSphere(bot, radius, col);
    } else {
        // Paddle runs along X axis
        Vector3 top = Vector3Add(center, (Vector3){ halfLen, 0, 0 });
        Vector3 bot = Vector3Subtract(center, (Vector3){ halfLen, 0, 0 });
        DrawCylinderEx(top, bot, radius, radius, 16, col);
        DrawSphere(top, radius, col);
        DrawSphere(bot, radius, col);
    }
}

static void DrawBall(Ball *ball) {
    if (!ball->active) return;
    DrawSphere(ball->position, BALL_RADIUS, ball->color);
    DrawSphereWires(ball->position, BALL_RADIUS, 8, 8, Fade(BLACK, 0.5f));
}

// ---------------------------------------------------------------------------
// Menu drawing
// ---------------------------------------------------------------------------

static void DrawMenu(void) {
    ClearBackground((Color){20, 20, 30, 255});

    const char *title = "BALLGAME";
    int tw = MeasureText(title, 60);
    DrawText(title, (SCREEN_WIDTH - tw) / 2, 80, 60, WHITE);

    if (menuState == MENU_MAIN) {
        const char *items[] = {
            "1. 1 Player",
            "2. 2 Players",
            "3. Online Play",
            "4. Exit"
        };
        for (int i = 0; i < 4; i++) {
            Color c = (i == menuSelection) ? YELLOW : LIGHTGRAY;
            const char *prefix = (i == menuSelection) ? "> " : "  ";
            char line[64];
            snprintf(line, sizeof(line), "%s%s", prefix, items[i]);
            DrawText(line, SCREEN_WIDTH / 2 - 150, 250 + i * 50, 32, c);
        }
        DrawText("W/S or Up/Down to navigate, Enter to select", SCREEN_WIDTH / 2 - 260, SCREEN_HEIGHT - 60, 20, GRAY);
    } else if (menuState == MENU_ONLINE) {
        DrawText("ONLINE PLAY", SCREEN_WIDTH / 2 - 110, 200, 40, WHITE);
        const char *items[] = { "1. Host Game", "2. Join Game", "3. LAN Play", "4. Back" };
        for (int i = 0; i < 4; i++) {
            Color c = (i == menuSelection) ? YELLOW : LIGHTGRAY;
            const char *prefix = (i == menuSelection) ? "> " : "  ";
            char line[64];
            snprintf(line, sizeof(line), "%s%s", prefix, items[i]);
            DrawText(line, SCREEN_WIDTH / 2 - 150, 280 + i * 50, 32, c);
        }
        DrawText("W/S to navigate, Enter to select, Esc to go back", SCREEN_WIDTH / 2 - 300, SCREEN_HEIGHT - 60, 20, GRAY);
    } else if (menuState == MENU_LAN) {
        DrawText("LAN PLAY", SCREEN_WIDTH / 2 - 80, 200, 40, WHITE);
        const char *items[] = { "1. Host LAN Game", "2. Find LAN Game", "3. Back" };
        for (int i = 0; i < 3; i++) {
            Color c = (i == menuSelection) ? YELLOW : LIGHTGRAY;
            const char *prefix = (i == menuSelection) ? "> " : "  ";
            char line[64];
            snprintf(line, sizeof(line), "%s%s", prefix, items[i]);
            DrawText(line, SCREEN_WIDTH / 2 - 150, 280 + i * 50, 32, c);
        }
        DrawText("W/S to navigate, Enter to select, Esc to go back", SCREEN_WIDTH / 2 - 300, SCREEN_HEIGHT - 60, 20, GRAY);
    } else if (menuState == MENU_LAN_HOST) {
        DrawText("HOSTING LAN GAME", SCREEN_WIDTH / 2 - 170, 200, 40, WHITE);
        char line[128];
        if (lanHostIp[0]) {
            snprintf(line, sizeof(line), "Your LAN IP: %s", lanHostIp);
        } else {
            snprintf(line, sizeof(line), "Your LAN IP: (unknown)");
        }
        DrawText(line, SCREEN_WIDTH / 2 - 200, 270, 28, LIGHTGRAY);
        snprintf(line, sizeof(line), "Port: %s", portInput);
        DrawText(line, SCREEN_WIDTH / 2 - 200, 310, 28, LIGHTGRAY);
        snprintf(line, sizeof(line), "Connected players: %d", numClients + 1);
        DrawText(line, SCREEN_WIDTH / 2 - 200, 350, 28, LIGHTGRAY);
        DrawText("Enter to start game, Esc to cancel", SCREEN_WIDTH / 2 - 220, 420, 22, YELLOW);
        if (statusTimer > 0.0f) {
            DrawText(statusMessage, SCREEN_WIDTH / 2 - MeasureText(statusMessage, 22) / 2, 500, 22, GREEN);
        }
    } else if (menuState == MENU_LAN_JOIN) {
        DrawText("FINDING LAN GAME", SCREEN_WIDTH / 2 - 170, 200, 40, WHITE);
        DrawText("Searching the local network for a host...", SCREEN_WIDTH / 2 - 260, 300, 24, LIGHTGRAY);
        if (statusTimer > 0.0f) {
            DrawText(statusMessage, SCREEN_WIDTH / 2 - MeasureText(statusMessage, 22) / 2, 360, 22, YELLOW);
        }
        DrawText("Press Esc to cancel", SCREEN_WIDTH / 2 - 120, 440, 22, GRAY);
    } else if (menuState == MENU_HOST) {
        DrawText("HOSTING", SCREEN_WIDTH / 2 - 60, 200, 40, WHITE);
        char line[128];
        snprintf(line, sizeof(line), "Port: %s", portInput);
        DrawText(line, SCREEN_WIDTH / 2 - 150, 280, 28, LIGHTGRAY);
        snprintf(line, sizeof(line), "Connected players: %d", numClients + 1);
        DrawText(line, SCREEN_WIDTH / 2 - 150, 330, 28, LIGHTGRAY);
        DrawText("Enter to start game, Esc to cancel", SCREEN_WIDTH / 2 - 220, 400, 22, YELLOW);
        if (statusTimer > 0.0f) {
            DrawText(statusMessage, SCREEN_WIDTH / 2 - MeasureText(statusMessage, 22) / 2, 500, 22, GREEN);
        }
    } else if (menuState == MENU_JOIN) {
        DrawText("JOIN GAME", SCREEN_WIDTH / 2 - 90, 200, 40, WHITE);
        char line[128];
        snprintf(line, sizeof(line), "IP:   %s%s", ipInput, textField == 0 ? "_" : "");
        DrawText(line, SCREEN_WIDTH / 2 - 200, 280, 28, textField == 0 ? YELLOW : LIGHTGRAY);
        snprintf(line, sizeof(line), "Port: %s%s", portInput, textField == 1 ? "_" : "");
        DrawText(line, SCREEN_WIDTH / 2 - 200, 330, 28, textField == 1 ? YELLOW : LIGHTGRAY);
        DrawText("Tab to switch field, Enter to connect, Esc to cancel", SCREEN_WIDTH / 2 - 320, 400, 22, GRAY);
        if (statusTimer > 0.0f) {
            DrawText(statusMessage, SCREEN_WIDTH / 2 - MeasureText(statusMessage, 22) / 2, 460, 22, RED);
        }
    } else if (menuState == MENU_CONNECTING) {
        DrawText("Connecting...", SCREEN_WIDTH / 2 - 100, 300, 40, WHITE);
        if (statusTimer > 0.0f) {
            DrawText(statusMessage, SCREEN_WIDTH / 2 - MeasureText(statusMessage, 22) / 2, 380, 22, YELLOW);
        }
        DrawText("Press Esc to cancel", SCREEN_WIDTH / 2 - 120, 440, 22, GRAY);
    }
}

static void DrawHUD(void) {
    // Score display
    for (int i = 0; i < NUM_PLAYERS; i++) {
        const char *names[] = { "P1 (You)", "P2", "P3", "P4" };
        char text[64];
        if (paddles[i].eliminated) {
            snprintf(text, sizeof(text), "%s: OUT", names[i]);
        } else {
            snprintf(text, sizeof(text), "%s: %d", names[i], paddles[i].score);
        }
        DrawText(text, 20, 20 + i * 30, 24, paddles[i].eliminated ? GRAY : paddles[i].color);
    }

    // Timer
    char timerText[32];
    int secs = (int)ceilf(timeRemaining);
    if (secs < 0) secs = 0;
    snprintf(timerText, sizeof(timerText), "%d", secs);
    int tw = MeasureText(timerText, 48);
    DrawText(timerText, (SCREEN_WIDTH - tw) / 2, 20, 48, secs <= 10 ? RED : WHITE);

    if (gameMode == MODE_2P) {
        DrawText("P1: A/D    P2: Left/Right", 20, SCREEN_HEIGHT - 40, 20, LIGHTGRAY);
    } else {
        DrawText("A/D to move paddle", 20, SCREEN_HEIGHT - 40, 20, LIGHTGRAY);
    }

    if (gameState == STATE_GAME_OVER) {
        const char *names[] = { "Player 1", "Player 2", "Player 3", "Player 4" };
        char text[64];
        snprintf(text, sizeof(text), "%s WINS!", names[winner]);
        int textWidth = MeasureText(text, 60);
        DrawRectangle(0, SCREEN_HEIGHT / 2 - 60, SCREEN_WIDTH, 120, Fade(BLACK, 0.7f));
        DrawText(text, (SCREEN_WIDTH - textWidth) / 2, SCREEN_HEIGHT / 2 - 30, 60, paddles[winner].color);
        DrawText("Press R to restart", (SCREEN_WIDTH - MeasureText("Press R to restart", 24)) / 2,
                 SCREEN_HEIGHT / 2 + 40, 24, WHITE);
    }
}

static void HandleTextInput(char *buf, int maxLen) {
    int key = GetCharPressed();
    while (key > 0) {
        if (key >= 32 && key < 127 && (int)strlen(buf) < maxLen - 1) {
            int len = (int)strlen(buf);
            buf[len] = (char)key;
            buf[len + 1] = '\0';
        }
        key = GetCharPressed();
    }
    if (IsKeyPressed(KEY_BACKSPACE)) {
        int len = (int)strlen(buf);
        if (len > 0) buf[len - 1] = '\0';
    }
}

static void UpdateMenu(void) {
    if (statusTimer > 0.0f) statusTimer -= GetFrameTime();

    if (menuState == MENU_MAIN) {
        if (IsKeyPressed(KEY_W) || IsKeyPressed(KEY_UP)) {
            menuSelection = (menuSelection + 3) % 4;
        }
        if (IsKeyPressed(KEY_S) || IsKeyPressed(KEY_DOWN)) {
            menuSelection = (menuSelection + 1) % 4;
        }
        if (IsKeyPressed(KEY_ESCAPE)) {
            CloseWindow();
            exit(0);
        }
        if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
            switch (menuSelection) {
                case 0:
                    gameMode = MODE_1P;
                    ResetGame();
                    menuState = MENU_IN_GAME;
                    break;
                case 1:
                    gameMode = MODE_2P;
                    ResetGame();
                    menuState = MENU_IN_GAME;
                    break;
                case 2:
                    menuState = MENU_ONLINE;
                    menuSelection = 0;
                    break;
                case 3:
                    CloseWindow();
                    exit(0);
                    break;
            }
        }
    } else if (menuState == MENU_ONLINE) {
        if (IsKeyPressed(KEY_W) || IsKeyPressed(KEY_UP)) {
            menuSelection = (menuSelection + 3) % 4;
        }
        if (IsKeyPressed(KEY_S) || IsKeyPressed(KEY_DOWN)) {
            menuSelection = (menuSelection + 1) % 4;
        }
        if (IsKeyPressed(KEY_ESCAPE)) {
            menuState = MENU_MAIN;
        }
        if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
            if (menuSelection == 0) {
                menuState = MENU_HOST;
                int port = atoi(portInput);
                if (port <= 0) port = DEFAULT_PORT;
                StartHosting(port);
            } else if (menuSelection == 1) {
                menuState = MENU_JOIN;
                textField = 0;
            } else if (menuSelection == 2) {
                menuState = MENU_LAN;
                menuSelection = 0;
            } else {
                menuState = MENU_MAIN;
            }
        }
    } else if (menuState == MENU_LAN) {
        if (IsKeyPressed(KEY_W) || IsKeyPressed(KEY_UP)) {
            menuSelection = (menuSelection + 2) % 3;
        }
        if (IsKeyPressed(KEY_S) || IsKeyPressed(KEY_DOWN)) {
            menuSelection = (menuSelection + 1) % 3;
        }
        if (IsKeyPressed(KEY_ESCAPE)) {
            menuState = MENU_ONLINE;
        }
        if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
            if (menuSelection == 0) {
                int port = atoi(portInput);
                if (port <= 0) port = DEFAULT_PORT;
                if (StartHosting(port)) {
                    menuState = MENU_LAN_HOST;
                }
            } else if (menuSelection == 1) {
                lanDiscoveryActive = false;
                menuState = MENU_LAN_JOIN;
            } else {
                menuState = MENU_ONLINE;
            }
        }
    } else if (menuState == MENU_LAN_HOST) {
        if (IsKeyPressed(KEY_ESCAPE)) {
            CloseNetworking();
            menuState = MENU_LAN;
        }
        if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
            gameMode = MODE_ONLINE;
            AssignWalls();
            ResetGame();
            netTimer = 0.0f;
            for (int c = 0; c < MAX_CLIENTS; c++) {
                if (!clients[c].active) continue;
                int32_t startMsg = MSG_START;
                sendto(netSocket, &startMsg, sizeof(startMsg), 0,
                       (struct sockaddr *)&clients[c].addr, sizeof(clients[c].addr));
            }
            menuState = MENU_IN_GAME;
        }
    } else if (menuState == MENU_LAN_JOIN) {
        if (IsKeyPressed(KEY_ESCAPE)) {
            lanDiscoveryActive = false;
            CloseNetworking();
            menuState = MENU_LAN;
        }
        int port = atoi(portInput);
        if (port <= 0) port = DEFAULT_PORT;
        if (DiscoverLanHost(port, GetFrameTime())) {
            if (StartJoining(discoveredIp, port)) {
                menuState = MENU_CONNECTING;
            }
        }
    } else if (menuState == MENU_HOST) {
        if (IsKeyPressed(KEY_ESCAPE)) {
            CloseNetworking();
            menuState = MENU_ONLINE;
        }
        if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
            gameMode = MODE_ONLINE;
            AssignWalls();
            ResetGame();
            netTimer = 0.0f;
            for (int c = 0; c < MAX_CLIENTS; c++) {
                if (!clients[c].active) continue;
                int32_t startMsg = MSG_START;
                sendto(netSocket, &startMsg, sizeof(startMsg), 0,
                       (struct sockaddr *)&clients[c].addr, sizeof(clients[c].addr));
            }
            menuState = MENU_IN_GAME;
        }
    } else if (menuState == MENU_JOIN) {
        if (IsKeyPressed(KEY_ESCAPE)) {
            CloseNetworking();
            menuState = MENU_ONLINE;
        }
        if (IsKeyPressed(KEY_TAB)) {
            textField = (textField + 1) % 2;
        }
        if (textField == 0) HandleTextInput(ipInput, TEXT_INPUT_MAX);
        else HandleTextInput(portInput, TEXT_INPUT_MAX);

        if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
            int port = atoi(portInput);
            if (port <= 0) port = DEFAULT_PORT;
            if (StartJoining(ipInput, port)) {
                menuState = MENU_CONNECTING;
            }
        }
    } else if (menuState == MENU_CONNECTING) {
        if (IsKeyPressed(KEY_ESCAPE)) {
            CloseNetworking();
            menuState = MENU_ONLINE;
        }
        // Send join request periodically until welcomed
        static float joinTimer = 0.0f;
        joinTimer -= GetFrameTime();
        if (joinTimer <= 0.0f) {
            joinTimer = 0.5f;
            int32_t joinMsg = MSG_JOIN;
            send(netSocket, &joinMsg, sizeof(joinMsg), 0);
        }
        ClientPollNetwork(GetFrameTime());
    }
}

int main(void) {
    InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "BallGame");
    SetTargetFPS(60);
    SetExitKey(KEY_NULL); // Don't quit on Escape; we handle it ourselves

    InitCamera();
    ResetGame();

    while (!WindowShouldClose()) {
        float dt = GetFrameTime();
        if (dt > 0.05f) dt = 0.05f;

        // Read local input once per frame
        localInput = 0.0f;
        if (IsKeyDown(KEY_A)) localInput -= 1.0f;
        if (IsKeyDown(KEY_D)) localInput += 1.0f;
        localInput2 = 0.0f;
        if (IsKeyDown(KEY_LEFT)) localInput2 -= 1.0f;
        if (IsKeyDown(KEY_RIGHT)) localInput2 += 1.0f;

        if (menuState != MENU_IN_GAME) {
            // Host must keep polling while waiting in the lobby so clients can join
            if (isHost && (menuState == MENU_HOST || menuState == MENU_LAN_HOST)) {
                HostPollNetwork(dt);
            }
            UpdateMenu();
            BeginDrawing();
            DrawMenu();
            EndDrawing();
            continue;
        }

        // Networking
        if (gameMode == MODE_ONLINE) {
            if (isHost) {
                HostPollNetwork(dt);
            } else if (isClient) {
                ClientPollNetwork(dt);
            }
        }

        // Escape during play returns to the main menu
        if (IsKeyPressed(KEY_ESCAPE)) {
            CloseNetworking();
            menuState = MENU_MAIN;
            menuSelection = 0;
            BeginDrawing();
            DrawMenu();
            EndDrawing();
            continue;
        }

        if (gameState == STATE_PLAYING) {
            if (gameMode != MODE_ONLINE || isHost) {
                // Host (or local) simulates the game
                timeRemaining -= dt;
                ballSpawnTimer -= dt;
                if (ballSpawnTimer <= 0.0f) {
                    SpawnBall();
                    ballSpawnTimer = BALL_SPAWN_INTERVAL;
                }
                for (int i = 0; i < NUM_PLAYERS; i++) {
                    UpdatePaddle(i, dt);
                }
                for (int i = 0; i < MAX_BALLS; i++) {
                    UpdateBall(&balls[i], dt);
                }
                CheckWinCondition();

                if (isHost) {
                    netTimer -= dt;
                    if (netTimer <= 0.0f) {
                        netTimer = 1.0f / NET_TICK_RATE;
                        HostBroadcastState();
                    }
                }
            }
        } else {
            gameOverTimer += dt;
            if (IsKeyPressed(KEY_R)) {
                ResetGame();
            }
            if (IsKeyPressed(KEY_ESCAPE)) {
                CloseNetworking();
                menuState = MENU_MAIN;
            }
        }

        BeginDrawing();
        ClearBackground((Color){20, 20, 30, 255});

        BeginMode3D(camera);
        DrawArena();
        for (int i = 0; i < NUM_PLAYERS; i++) {
            DrawPaddle(i);
        }
        for (int i = 0; i < MAX_BALLS; i++) {
            DrawBall(&balls[i]);
        }
        EndMode3D();

        DrawHUD();
        EndDrawing();
    }

    CloseNetworking();
    CloseWindow();
    return 0;
}
