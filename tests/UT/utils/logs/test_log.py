#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import sys
from io import StringIO
import unittest
import logging
import importlib
import contextlib
import re
from pathlib import Path
from unittest import mock


class TestLog(unittest.TestCase):
    def setUp(self):
        """修改logger中的stream为StringIO,进行日志捕获"""
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        self.string_io = StringIO()
        for handler in logger.handlers:
            if handler.__class__ is logging.StreamHandler:
                handler.stream = self.string_io

    def tearDown(self):
        """回退StringIO为正常日志功能"""
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        for handler in logger.handlers:
            if handler.__class__ is logging.StreamHandler:
                handler.stream = sys.stdout

    def test_log_inject(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        inject_chars = [
            '\f',
            '\r',
            '\b',
            '\t',
            '\v',
            '\n',
            '\u000a',
            '\u000d',
            '\u000c',
            '\u000b',
            '\u0008',
            '\u007f',
            '\u0009',
        ]
        for inject in inject_chars:
            logger.info("test %s inject", inject)
            self.assertNotIn(inject, self.string_io.getvalue().rstrip('\n'))
            # 清空StringIO
            self.string_io.truncate(0)
            self.string_io.seek(0)

    def test_log_repetitive_space(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        error_log = "test" + "  " * 10 + "logs!"
        logger.info(error_log)
        self.assertNotIn("  ", self.string_io.getvalue().rstrip('\n'))
        # 清空StringIO
        self.string_io.truncate(0)
        self.string_io.seek(0)

    def test_log_long_str(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        max_log_string_len = getattr(lib, 'MAX_LOG_STRING_LEN')
        error_log = "test_long_str " * 1024
        logger.info(error_log)
        self.assertLessEqual(len(self.string_io.getvalue().rstrip('\n')), max_log_string_len)
        # 清空StringIO
        self.string_io.truncate(0)
        self.string_io.seek(0)

    def test_log_func(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        try:
            logger.critical("Test critical!")
            logger.debug("Test debug!")
            logger.error("Test error!")
            logger.warning("Test warning!")
            logger.info("Test info!")
        except Exception as e:
            self.fail(f"An exception was raised: {e}")


class _RecordCollector(logging.Handler):
    """Collect formatted log messages for assertions."""

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class TestLoggerFrameworkContract(unittest.TestCase):
    """Contract tests for the mindie-sd logging framework.

    Covers: no root logger bypass, bootstrap-window fallback, no root pollution
    and log throttling semantics.
    """

    LOG_MODULE = 'mindiesd.utils.logs.logging'

    def setUp(self):
        self.logs = importlib.import_module(self.LOG_MODULE)
        self._lg = self.logs.logger
        self._root = logging.getLogger()
        self._saved = (
            list(self._lg.handlers),
            self._lg.propagate,
            self._lg.level,
            list(self._root.handlers),
            self._root.level,
        )
        throttle_filter = getattr(self.logs, '_log_throttle_filter', None)
        if throttle_filter is not None:
            throttle_filter._last_emit.clear()

    def tearDown(self):
        lg_handlers, lg_propagate, lg_level, root_handlers, root_level = self._saved
        for handler in list(self._lg.handlers):
            self._lg.removeHandler(handler)
        for handler in lg_handlers:
            self._lg.addHandler(handler)
        self._lg.propagate = lg_propagate
        self._lg.setLevel(lg_level)
        for handler in list(self._root.handlers):
            self._root.removeHandler(handler)
        for handler in root_handlers:
            self._root.addHandler(handler)
        self._root.setLevel(root_level)
        throttle_filter = getattr(self.logs, '_log_throttle_filter', None)
        if throttle_filter is not None:
            throttle_filter._last_emit.clear()

    def _detach_all_handlers(self):
        for handler in list(self._lg.handlers):
            self._lg.removeHandler(handler)
        for handler in list(self._root.handlers):
            self._root.removeHandler(handler)
        self._root.setLevel(logging.WARNING)

    def _attach_collector(self):
        self._detach_all_handlers()
        self._lg.propagate = False
        self._lg.setLevel(logging.DEBUG)
        collector = _RecordCollector()
        self._lg.addHandler(collector)
        return collector

    def test_01_no_root_logger_calls_in_framework(self):
        """The framework must not call logging.<level>() directly."""
        source = Path(self.logs.__file__).read_text(encoding='utf-8')
        hits = re.findall(r'\blogging\.(?:debug|info|warning|error|critical)\s*\(', source)
        self.assertEqual(hits, [], 'root logger call found, use logger.<level>: %s' % hits)

    def test_02_invalid_level_warns_via_component_logger(self):
        """An invalid log level must be reported through the component logger."""
        spy = mock.Mock(spec=logging.Logger)
        with mock.patch.object(self.logs, 'logger', spy):
            with self.assertRaises(ValueError):
                self.logs.str_to_loglevel('bogus')
        spy.warning.assert_called_once()

    def test_03_warning_survives_before_handlers_attached(self):
        """A warning emitted before init_logger finishes must still reach stderr."""
        self._detach_all_handlers()
        self._lg.propagate = True
        self._lg.setLevel(logging.NOTSET)
        buffer = StringIO()
        with contextlib.redirect_stderr(buffer):
            self._lg.warning('bootstrap probe %s', 'v')
        self.assertIn('bootstrap probe v', buffer.getvalue())

    def test_04_component_logger_does_not_attach_root_handler(self):
        """Logging through the component logger must not trigger basicConfig."""
        self._detach_all_handlers()
        self._lg.propagate = True
        self._lg.setLevel(logging.NOTSET)
        with contextlib.redirect_stderr(StringIO()):
            self._lg.warning('no-pollution probe')
        self.assertEqual(self._root.handlers, [], 'root handler was attached')

    def test_05_throttle_suppresses_repeated_warning(self):
        """Repeated warnings from the same source line emit only once."""
        collector = self._attach_collector()
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for _ in range(5):
                self._lg.warning('repeated warning')
        self.assertEqual(len(collector.messages), 1)

    def test_06_throttle_resumes_after_window(self):
        """The same source line is emitted again once the window expires."""
        collector = self._attach_collector()
        window = self.logs.THROTTLE_WINDOW_SECONDS
        base = 1000.0
        now = [base]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for elapsed in (0.0, window - 1, window + 1):
                now[0] = base + elapsed
                self._lg.warning('window probe')
        self.assertEqual(len(collector.messages), 2, 'expected one at t=0 and one after the window')

    def test_07_throttle_applies_to_error_and_info(self):
        """ERROR and INFO records are throttled like WARNING; other lines stay distinct."""
        collector = self._attach_collector()
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for _ in range(3):
                self._lg.error('repeated error')
            for _ in range(3):
                self._lg.info('repeated info')
            self._lg.warning('line A')
            self._lg.warning('line B')
        self.assertEqual(len(collector.messages), 4, collector.messages)

    @staticmethod
    def _forward_warning(logger, message):
        """Stand-in for a wrapper function: every caller shares this one line."""
        logger.warning(message)

    def test_08_throttle_keeps_distinct_messages_from_same_line(self):
        """Callers sharing one wrapper line must not collapse into a single entry."""
        collector = self._attach_collector()
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            self._forward_warning(self._lg, 'disk full')
            self._forward_warning(self._lg, 'disk full')
            self._forward_warning(self._lg, 'dns timeout')
        self.assertEqual(len(collector.messages), 2, collector.messages)

    def test_09_throttle_keeps_warnings_with_different_arguments(self):
        """Warnings differing only in arguments must all be printed.

        A model name, shape or device id carried as an argument must never be
        swallowed just because another call on the same line used another value.
        """
        collector = self._attach_collector()
        throttle = self.logs._log_throttle_filter
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for _ in range(2):
                # one single source line, so the second round is a pure duplicate
                for index in range(3):
                    self._lg.warning('model=%s shape=%s failed', 'model_%d' % index, (1, index))
        self.assertEqual(len(collector.messages), 3, collector.messages)
        self.assertEqual(len(throttle._last_emit), 3, 'key must include the formatted message')

    def test_10_throttle_key_layout(self):
        """The throttle key is (pathname, lineno, levelno, formatted message)."""
        collector = self._attach_collector()
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            self._lg.warning('layout probe id=%s', 7)
        self.assertEqual(len(collector.messages), 1)
        (key,) = self.logs._log_throttle_filter._last_emit
        self.assertEqual(len(key), 4)
        self.assertTrue(key[0].endswith('.py'), key[0])
        self.assertIsInstance(key[1], int)
        self.assertEqual(key[2], logging.WARNING)
        self.assertEqual(key[3], 'layout probe id=7')

    @staticmethod
    def _make_record(message, levelno=logging.WARNING):
        return logging.LogRecord('probe', levelno, 'probe.py', 10, message, None, None)

    def test_11_throttle_cache_evicts_oldest_entries(self):
        """The key cache is capped and evicts the oldest entry first."""
        self.assertEqual(self.logs.THROTTLE_MAX_KEYS, 40000)
        throttle = self.logs.LogThrottleFilter(max_keys=3)
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for name in ('k1', 'k2', 'k3'):
                self.assertTrue(throttle.filter(self._make_record(name)))
            self.assertEqual([key[3] for key in throttle._last_emit], ['k1', 'k2', 'k3'])

            # cache is full: k4 evicts the oldest entry, k1
            self.assertTrue(throttle.filter(self._make_record('k4')))
            self.assertEqual([key[3] for key in throttle._last_emit], ['k2', 'k3', 'k4'])

            # k1 was evicted, so it is printed again inside the same window
            self.assertTrue(throttle.filter(self._make_record('k1')))
            self.assertEqual([key[3] for key in throttle._last_emit], ['k3', 'k4', 'k1'])

            # k4 is still cached and must stay suppressed
            self.assertFalse(throttle.filter(self._make_record('k4')))

    def test_12_throttle_failure_is_fail_open(self):
        """A failure inside the throttle must not propagate to the caller."""
        throttle = self.logs.LogThrottleFilter()
        broken_clock = RuntimeError('clock is broken')
        with mock.patch.object(self.logs, '_throttle_clock', side_effect=broken_clock):
            with mock.patch.object(throttle, '_report_self_error') as report:
                self.assertTrue(throttle.filter(self._make_record('boom')))
                report.assert_called_once()

    def test_13_self_error_is_reported_once_and_never_escapes(self):
        """Self reporting happens once and cannot raise a second failure."""
        throttle = self.logs.LogThrottleFilter()
        with mock.patch.object(self.logs, 'logger') as logger_mock:
            logger_mock.error.side_effect = RuntimeError('logging is broken as well')
            throttle._report_self_error()
            throttle._report_self_error()
        self.assertEqual(logger_mock.error.call_count, 1)

    def test_14_debug_is_not_throttled(self):
        """DEBUG records always pass through and never enter the throttle cache."""
        collector = self._attach_collector()
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for _ in range(5):
                self._lg.debug('repeated debug')
            for _ in range(2):
                self._lg.critical('repeated critical')
        self.assertEqual(len(collector.messages), 6, collector.messages)
        keys = list(self.logs._log_throttle_filter._last_emit)
        self.assertEqual(len(keys), 1, keys)
        self.assertEqual(keys[0][2], logging.CRITICAL)
        self.assertTrue(all(key[2] != logging.DEBUG for key in keys))

    def test_15_all_levels_share_one_cache(self):
        """INFO, WARNING, ERROR and CRITICAL can each emit once per window."""
        collector = self._attach_collector()
        now = [1000.0]
        with mock.patch.object(self.logs, '_throttle_clock', lambda: now[0]):
            for _ in range(3):
                for level in (logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
                    self._lg.log(level, 'level probe %s', level)
        self.assertEqual(len(collector.messages), 4, collector.messages)
        self.assertEqual(
            {key[2] for key in self.logs._log_throttle_filter._last_emit},
            {logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL},
        )

    def test_16_no_bypass_logging_channel_in_package(self):
        """No package module may bypass the framework logger."""
        package_root = Path(self.logs.__file__).resolve().parents[2]
        patterns = (
            re.compile(r'^\s*print\s*\(', re.MULTILINE),
            re.compile(r'\blogging\.(?:debug|info|warning|warn|error|critical)\s*\('),
            re.compile(r'\bwarnings\.(?:warn|warn_explicit)\s*\('),
        )
        offenders = []
        for path in sorted(package_root.rglob('*.py')):
            rel_path = path.relative_to(package_root)
            if rel_path.parts[0] == 'plugin':
                # build-time generated plugin artifacts, not part of the source tree
                continue
            text = path.read_text(encoding='utf-8', errors='ignore')
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    line = text.count('\n', 0, match.start()) + 1
                    offenders.append('%s:%d' % (rel_path, line))
        self.assertEqual(offenders, [], offenders)


if __name__ == '__main__':
    unittest.main()
