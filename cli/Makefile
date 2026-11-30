CXX      := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread -Isrc
LDFLAGS  := -pthread

SRCS     := src/main.cpp \
            src/config.cpp \
            src/logger.cpp \
            src/hardware.cpp \
            src/gguf.cpp \
            src/http_client.cpp \
            src/evaluator.cpp \
            src/optimizer.cpp \
            src/reporter.cpp

HEADERS  := $(wildcard src/*.hpp)
OBJS     := $(SRCS:.cpp=.o)
TARGET   := llama-opt

LIB_OBJS  := $(filter-out src/main.o,$(OBJS))
TEST_OBJS := tests/test_suite.o $(LIB_OBJS)

.PHONY: all clean test

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

test: llama-opt-tests
	./llama-opt-tests

llama-opt-tests: $(TEST_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(OBJS) tests/test_suite.o $(TARGET) llama-opt-tests
