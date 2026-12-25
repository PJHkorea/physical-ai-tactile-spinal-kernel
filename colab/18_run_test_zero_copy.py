!g++ -O3 -std=c++17 -shared -fPIC -I. $(python3 -m pybind11 --includes) zero_copy_bridge.cpp -o zc_bridge.so
!PYTHONPATH=. python3 test_zero_copy_bridge.py
