"""CRC32 for the ROS 2 ``unitree_hg/LowCmd`` message.

Adapted from ``unitree_sdk2_python`` (BSD 3-Clause, (c) Unitree Robotics). The
upstream ``CRC.Crc()`` dispatches on the DDS ``__idl_typename__`` attribute,
which ROS 2 messages do not carry, so the HG-LowCmd packing is kept here and
applied to the ROS message directly (field layout is identical: mode_pr,
mode_machine, 35x motor_cmd{mode,q,dq,tau,kp,kd,reserve}, reserve[4], crc).

The fast CRC kernel is loaded from the installed ``unitree_sdk2py`` package
(no binaries vendored in this repo); if unavailable, a pure-python fallback
is used (identical result, just slower).
"""

import ctypes
import os
import platform
import struct


class Singleton:
    __instance = None

    def __new__(cls, *args, **kwargs):
        if cls.__instance is None:
            cls.__instance = super(Singleton, cls).__new__(cls)
        return cls.__instance

    def __init__(self):
        pass


def _load_crc_lib():
    """Load Unitree's crc32_core from the installed unitree_sdk2py package."""
    if platform.system() != "Linux":
        return None
    try:
        import unitree_sdk2py
        lib_dir = os.path.join(os.path.dirname(unitree_sdk2py.__file__), "utils", "lib")
        machine = platform.machine()
        if machine == "x86_64":
            lib = ctypes.CDLL(os.path.join(lib_dir, "crc_amd64.so"))
        elif machine == "aarch64":
            lib = ctypes.CDLL(os.path.join(lib_dir, "crc_aarch64.so"))
        else:
            return None
        lib.crc32_core.argtypes = (ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32)
        lib.crc32_core.restype = ctypes.c_uint32
        return lib
    except (ImportError, OSError):
        return None


class CRC(Singleton):
    def __init__(self):
        # 4 bytes aligned, little-endian format. size 1004
        self.__packFmtHGLowCmd = '<2B2x' + 'B3x5fI' * 35 + '5I'
        self.crc_lib = _load_crc_lib()

    def Crc(self, msg):
        return self.__Crc32(self.__PackHGLowCmd(msg))

    def __PackHGLowCmd(self, cmd):
        origData = []
        origData.append(cmd.mode_pr)
        origData.append(cmd.mode_machine)

        for i in range(35):
            origData.append(cmd.motor_cmd[i].mode)
            origData.append(cmd.motor_cmd[i].q)
            origData.append(cmd.motor_cmd[i].dq)
            origData.append(cmd.motor_cmd[i].tau)
            origData.append(cmd.motor_cmd[i].kp)
            origData.append(cmd.motor_cmd[i].kd)
            origData.append(cmd.motor_cmd[i].reserve)

        origData.extend(cmd.reserve)
        origData.append(cmd.crc)

        return self.__Trans(struct.pack(self.__packFmtHGLowCmd, *origData))

    def __Trans(self, packData):
        calcData = []
        calcLen = ((len(packData) >> 2) - 1)

        for i in range(calcLen):
            d = ((packData[i * 4 + 3] << 24) | (packData[i * 4 + 2] << 16)
                 | (packData[i * 4 + 1] << 8) | (packData[i * 4]))
            calcData.append(d)

        return calcData

    def _crc_py(self, data):
        bit = 0
        crc = 0xFFFFFFFF
        polynomial = 0x04c11db7

        for i in range(len(data)):
            bit = 1 << 31
            current = data[i]

            for b in range(32):
                if crc & 0x80000000:
                    crc = (crc << 1) & 0xFFFFFFFF
                    crc ^= polynomial
                else:
                    crc = (crc << 1) & 0xFFFFFFFF

                if current & bit:
                    crc ^= polynomial

                bit >>= 1

        return crc

    def _crc_ctypes(self, data):
        uint32_array = (ctypes.c_uint32 * len(data))(*data)
        return self.crc_lib.crc32_core(uint32_array, len(data))

    def __Crc32(self, data):
        if self.crc_lib is not None:
            return self._crc_ctypes(data)
        return self._crc_py(data)
