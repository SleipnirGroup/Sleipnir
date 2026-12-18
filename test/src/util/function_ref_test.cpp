// Copyright (c) Sleipnir contributors

#include <memory>
#include <type_traits>

#include <catch2/catch_test_macros.hpp>
#include <sleipnir/util/function_ref.hpp>

namespace {

int add(int a, int b) {
  return a + b;
}

int subtract(int a, int b) {
  return a - b;
}

}  // namespace

TEST_CASE("function_ref - Function pointer", "[function_ref]") {
  slp::function_ref<int(int, int)> f = add;
  CHECK(f(1, 2) == 3);

  // Deduction guide
  slp::function_ref g = subtract;
  CHECK(g(1, 2) == -1);

  // Refers to the function, not to the temporary function pointer
  slp::function_ref<int(int, int)> h = &subtract;
  CHECK(h(1, 2) == -1);
}

TEST_CASE("function_ref - Lambda", "[function_ref]") {
  int calls = 0;
  auto lambda = [&](int a) {
    ++calls;
    return 2 * a;
  };

  slp::function_ref<int(int)> f = lambda;
  CHECK(f(3) == 6);
  CHECK(f(4) == 8);
  CHECK(calls == 2);
}

TEST_CASE("function_ref - Refers to callable", "[function_ref]") {
  struct Counter {
    int count = 0;
    int operator()() { return ++count; }
  };

  Counter counter;
  slp::function_ref<int()> f = counter;

  CHECK(f() == 1);
  CHECK(f() == 2);

  // Calls modify the referred callable, not a copy
  CHECK(counter.count == 2);
}

TEST_CASE("function_ref - Return conversion", "[function_ref]") {
  auto lambda = [](int a) { return a; };

  slp::function_ref<double(int)> f = lambda;
  CHECK(f(3) == 3.0);

  slp::function_ref<void(int)> g = lambda;
  g(3);
}

TEST_CASE("function_ref - Argument forwarding", "[function_ref]") {
  auto increment = [](int& a) { ++a; };
  slp::function_ref<void(int&)> f = increment;

  int value = 1;
  f(value);
  CHECK(value == 2);

  auto take = [](std::unique_ptr<int> p) { return *p; };
  slp::function_ref<int(std::unique_ptr<int>)> g = take;
  CHECK(g(std::make_unique<int>(5)) == 5);
}

TEST_CASE("function_ref - Copy", "[function_ref]") {
  slp::function_ref<int(int, int)> f1 = add;
  slp::function_ref<int(int, int)> f2 = f1;
  CHECK(f2(1, 2) == 3);

  slp::function_ref<int(int, int)> f3 = subtract;
  f3 = f1;
  CHECK(f3(1, 2) == 3);

  // Copies refer to f1's callable, not to f1
  f1 = subtract;
  CHECK(f1(1, 2) == -1);
  CHECK(f2(1, 2) == 3);
  CHECK(f3(1, 2) == 3);
}

TEST_CASE("function_ref - Assign function", "[function_ref]") {
  slp::function_ref<int(int, int)> f = add;
  CHECK(f(1, 2) == 3);

  f = subtract;
  CHECK(f(1, 2) == -1);

  f = &add;
  CHECK(f(1, 2) == 3);

  // Assigning other callables is deleted
  auto multiply = [](int a, int b) { return a * b; };
  static_assert(!std::is_assignable_v<slp::function_ref<int(int, int)>&,
                                      decltype(multiply)&>);
}
