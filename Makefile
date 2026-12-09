CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c11
LDFLAGS = -lraylib -lGL -lm -lpthread -ldl -lrt -lX11

ballgame: ballGame.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f ballgame

.PHONY: clean
