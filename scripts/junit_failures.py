#!/usr/bin/env python3
"""Prints the failed tests a nextest JUnit report names, one `binary test` a line."""

import sys
import xml.etree.ElementTree as ET

for case in ET.parse(sys.argv[1]).getroot().iter("testcase"):
    if case.find("failure") is not None or case.find("error") is not None:
        print(f"{case.get('classname')} {case.get('name')}")
