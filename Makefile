CXX      := mpicxx
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fopenmp -Iinclude $(shell pkg-config --cflags opencv4)
LDFLAGS  := -fopenmp $(shell pkg-config --libs opencv4)

SRCS   := $(wildcard src/*.cpp)
OBJS   := $(patsubst src/%.cpp,build/%.o,$(SRCS))
TARGET := main

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build $(TARGET)
