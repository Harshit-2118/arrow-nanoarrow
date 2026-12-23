# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import pytest

import nanoarrow as na
from nanoarrow.c_array import allocate_c_array
from nanoarrow.c_array_stream import allocate_c_array_stream
from nanoarrow.c_schema import allocate_c_schema

pa = pytest.importorskip("pyarrow")


class SchemaWrapper:
    def __init__(self, schema):
        self.schema = schema

    def __arrow_c_schema__(self):
        return self.schema.__arrow_c_schema__()


class ArrayWrapper:
    def __init__(self, array):
        self.array = array

    def __arrow_c_array__(self, requested_schema=None):
        return self.array.__arrow_c_array__(requested_schema=requested_schema)


class StreamWrapper:
    def __init__(self, stream):
        self.stream = stream

    def __arrow_c_stream__(self, requested_schema=None):
        return self.stream.__arrow_c_stream__(requested_schema=requested_schema)


def test_schema():
    pa_schema = pa.schema([pa.field("some_name", pa.int32())])

    for schema_obj in [pa_schema, SchemaWrapper(pa_schema)]:
        schema = na.c_schema(schema_obj)
        # some basic validation
        assert schema.is_valid()
        assert schema.format == "+s"
        assert schema._to_string(recursive=True) == "struct<some_name: int32>"

        # roundtrip
        pa_schema2 = pa.schema(schema)
        assert pa_schema2.equals(pa_schema)
        # schemas stay valid because it exports a deep copy
        del pa_schema2
        assert schema.is_valid()


def test_array():
    pa_arr = pa.array([1, 2, 3], pa.int32())

    for arr_obj in [pa_arr, ArrayWrapper(pa_arr)]:
        array = na.c_array(arr_obj)
        # some basic validation
        assert array.is_valid()
        assert len(array) == 3
        assert array.schema._to_string(recursive=True) == "int32"

        # roundtrip
        pa_arr2 = pa.array(array)
        assert pa_arr2.equals(pa_arr)
        del pa_arr2
        assert array.is_valid()


def test_array_requested_schema():
    pa_arr = pa.array([1, 2, 3], pa.int32())
    array = na.c_array(pa_arr, schema=pa.int64())
    assert array.schema.format == "l"


@pytest.mark.parametrize(
    "arrow_type, requested_type, values",
    [
        (pa.int8(), pa.int16(), [-128, None, 127]),
        (pa.int32(), pa.int64(), [-2147483648, None, 2147483647]),
        (pa.uint32(), pa.uint64(), [0, None, 4294967295]),
        (pa.int16(), pa.int64(), []),
    ],
)
def test_c_array_requested_integer_widening(arrow_type, requested_type, values):
    sliced = pa.array([42, *values, 43], type=arrow_type).slice(1, len(values))
    array = na.c_array(sliced)

    out = na.c_array(array, schema=requested_type)
    assert pa.array(out).equals(pa.array(values, type=requested_type))

    # The original array and both exports remain independently usable.
    assert pa.array(array).equals(sliced)
    assert pa.array(na.c_array(array, schema=requested_type)).equals(pa.array(out))


@pytest.mark.parametrize(
    "source, requested_schema",
    [
        (pa.array([1], type=pa.int64()), pa.int32()),
        (pa.array([1], type=pa.int32()), pa.uint64()),
        (pa.array([1], type=pa.date32()), pa.int64()),
        (
            pa.array([None], type=pa.int32()),
            pa.field("value", pa.int64(), nullable=False),
        ),
    ],
)
def test_c_array_requested_integer_widening_rejects_unsupported(
    source, requested_schema
):
    array = na.c_array(source)
    with pytest.raises(NotImplementedError, match="requested_schema"):
        na.c_array(array, schema=requested_schema)


def test_c_array_requested_integer_widening_required_slice():
    source = pa.array([None, 1, 2, None], type=pa.int8()).slice(1, 2)
    target = pa.field("wide", pa.int64(), nullable=False, metadata={"key": "value"})
    out = na.c_array(na.c_array(source), schema=target)
    assert out.schema.name == "wide"
    assert out.schema.flags == 0
    assert dict(out.schema.metadata) == {b"key": b"value"}
    assert pa.array(out).to_pylist() == [1, 2]


def test_c_array_requested_integer_widening_skips_logical_types():
    source = na.c_array(pa.array([1], type=pa.int8()))
    extension = pa.field(
        "ext", pa.int64(), metadata={b"ARROW:extension:name": b"example"}
    )
    for target in (extension, pa.dictionary(pa.int64(), pa.string()), pa.date64()):
        with pytest.raises(NotImplementedError, match="requested_schema"):
            na.c_array(source, schema=target)


def test_array_stream():
    pa_table = pa.table({"some_column": pa.array([1, 2, 3], pa.int32())})

    for stream_obj in [pa_table, StreamWrapper(pa_table)]:
        array_stream = na.c_array_stream(stream_obj)
        # some basic validation
        assert array_stream.is_valid()
        array = array_stream.get_next()
        assert len(array) == 3
        assert (
            array_stream.get_schema()._to_string(recursive=True)
            == "struct<some_column: int32>"
        )

        # roundtrip
        array_stream = na.c_array_stream(stream_obj)
        pa_table2 = pa.table(array_stream)
        assert pa_table2.equals(pa_table)
        # exporting a stream marks the original object as released (it is moved)
        assert not array_stream.is_valid()
        # and thus exporting a second time doesn't work
        with pytest.raises(RuntimeError):
            pa.table(array_stream)


def test_array_stream_requested_schema():
    pa_table = pa.table({"some_column": pa.array([1, 2, 3], pa.int32())})
    schema2 = pa.schema([pa.field("some_column", pa.int64())])

    try:
        stream = na.c_array_stream(pa_table, schema=schema2)
        assert stream.get_schema().child(0).format == "l"
    except NotImplementedError:
        # Was not implemented before pyarrow 16.0.0
        pass


def test_export_invalid():
    schema = allocate_c_schema()
    assert schema.is_valid() is False

    with pytest.raises(RuntimeError, match="schema is released"):
        pa.schema(schema)

    array = allocate_c_array()
    assert array.is_valid() is False
    with pytest.raises(RuntimeError, match="CArray is released"):
        pa.array(array)

    array_stream = allocate_c_array_stream()
    assert array_stream.is_valid() is False
    with pytest.raises(RuntimeError, match="array stream is released"):
        pa.table(array_stream)


def test_import_from_c_errors():
    from nanoarrow.c_array import CArray
    from nanoarrow.c_array_stream import CArrayStream
    from nanoarrow.c_schema import CSchema

    # ensure proper error is raised in case of wrong object or wrong capsule
    pa_arr = pa.array([1, 2, 3], pa.int32())

    with pytest.raises(
        ValueError,
        match="PyCapsule_GetPointer called with invalid PyCapsule object",
    ):
        CSchema._import_from_c_capsule("wrong")

    with pytest.raises(
        ValueError,
        match="PyCapsule_GetPointer called with invalid PyCapsule object",
    ):
        CSchema._import_from_c_capsule(pa_arr.__arrow_c_array__())

    with pytest.raises(
        ValueError,
        match="PyCapsule_GetPointer called with invalid PyCapsule object",
    ):
        CArray._import_from_c_capsule("wrong", "wrong")

    with pytest.raises(
        ValueError,
        match="PyCapsule_GetPointer called with invalid PyCapsule object",
    ):
        CArray._import_from_c_capsule(
            pa_arr.__arrow_c_array__(), pa_arr.type.__arrow_c_schema__()
        )

    with pytest.raises(
        ValueError,
        match="PyCapsule_GetPointer called with invalid PyCapsule object",
    ):
        CArrayStream._import_from_c_capsule("wrong")

    with pytest.raises(
        ValueError,
        match="PyCapsule_GetPointer called with invalid PyCapsule object",
    ):
        CArrayStream._import_from_c_capsule(pa_arr.__arrow_c_array__())
