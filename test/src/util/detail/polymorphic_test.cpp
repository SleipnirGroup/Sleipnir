// Copyright (c) Sleipnir contributors

#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <sleipnir/util/detail/polymorphic.hpp>

namespace {

class Base {
 public:
  virtual ~Base() = default;
  virtual int value() const = 0;
};

// Counts its live instances in *live
class Derived final : public Base {
 public:
  Derived(int value, int* live) : m_value{value}, m_live{live} { ++*m_live; }

  Derived(const Derived& other) : m_value{other.m_value}, m_live{other.m_live} {
    ++*m_live;
  }

  ~Derived() override { --*m_live; }

  int value() const override { return m_value; }

  void set_value(int value) { m_value = value; }

 private:
  int m_value;
  int* m_live;
};

}  // namespace

TEST_CASE("polymorphic - Construct", "[polymorphic]") {
  int live = 0;

  {
    slp::detail::polymorphic<Base> p{Derived{1, &live}};

    CHECK(p->value() == 1);
    CHECK((*p).value() == 1);
    CHECK(!p.valueless_after_move());
    CHECK(live == 1);
  }

  CHECK(live == 0);
}

TEST_CASE("polymorphic - Copy", "[polymorphic]") {
  int live = 0;

  {
    slp::detail::polymorphic<Base> p1{Derived{1, &live}};
    slp::detail::polymorphic<Base> p2 = p1;

    CHECK(live == 2);

    // The copy owns a separate object of the derived type
    static_cast<Derived&>(*p2).set_value(2);
    CHECK(p1->value() == 1);
    CHECK(p2->value() == 2);

    slp::detail::polymorphic<Base> p3{Derived{3, &live}};
    p3 = p1;

    CHECK(live == 3);
    CHECK(p3->value() == 1);
  }

  CHECK(live == 0);
}

TEST_CASE("polymorphic - Move", "[polymorphic]") {
  int live = 0;

  {
    slp::detail::polymorphic<Base> p1{Derived{1, &live}};
    slp::detail::polymorphic<Base> p2 = std::move(p1);

    CHECK(live == 1);
    CHECK(p1.valueless_after_move());  // NOLINT(bugprone-use-after-move)
    CHECK(p2->value() == 1);

    slp::detail::polymorphic<Base> p3{Derived{3, &live}};
    p3 = std::move(p2);

    CHECK(live == 1);
    CHECK(p2.valueless_after_move());  // NOLINT(bugprone-use-after-move)
    CHECK(p3->value() == 1);

    // A copy of a valueless polymorphic is valueless
    slp::detail::polymorphic<Base> p4 = p1;
    CHECK(p4.valueless_after_move());
  }

  CHECK(live == 0);
}
