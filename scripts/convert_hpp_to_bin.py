#!/usr/bin/env python3

import argparse, os, sys

ERA = 1  # argument error
ERR = 2  # read error
ERS = 3  # syntax error or keyboard interrupt
ERW = 4  # write error
error_code = 0
need_tail = True
def isAl_Num(l):
    #           'A'    -    'Z'          'a'    -    'z'           '0'    -    '9'    '_'
    return (l >= 65 and l <= 90) or (l >= 97 and l <= 122) or (l >= 48 and l <= 57) or 95 == l
def cleanFile(nm):
    global error_code, need_tail
    try:
        if os.path.exists(nm):
            os.remove(nm)
    except KeyboardInterrupt:
        try:
            if os.path.exists(nm):
                os.remove(nm)
        except:
            print(f"{ERP}error deleting \"{nm}\"")
            need_tail = True
            error_code = ERW
    except:
        print(f"{ERP}error deleting \"{nm}\"")
        need_tail = True
        error_code = ERW

parser = argparse.ArgumentParser(description="Converts embedded in *.hpo tokenizers into binary form.")
parser.add_argument("-i", "--input-hpp", required=True, help="input file, format is strictly \"name[] = {0x00,0x01,0x02};\"")
parser.add_argument("-o", "--output-bin", required=True, help="decoded binary file")
parser.add_argument("-b", "--buffer-size", type=int, default=655360, required=False, help="parser buffer size, needs 10x free memory")
parser.add_argument("-x", "--xxd-compat", action="store_true", required=False, help="xxd compatibility mode (xxd -i in out), relaxed syntax, 6 times slower")
args = parser.parse_args()
BUFSIZE = max(1, args.buffer_size)
ERP = f"\n{sys.argv[0]}: "
IFL = f"\"{args.input_hpp}\""
TFL = f"{args.output_bin}_sd_tmp"
NXD = not args.xxd_compat
if not (os.path.exists(args.input_hpp) and os.path.isfile(args.input_hpp)):
    print(f"{ERP}{IFL} is not a file\n")
    # do not clean any output files because if nonexistent input was given,
    # it could mean that input and output arguments might be swapped by error
    # and input can be accidentally deleted
    quit(ERA)
if args.input_hpp == args.output_bin or (os.path.exists(args.output_bin) and os.path.samefile(args.input_hpp, args.output_bin)):
    print(f"{ERP}overwriting of input file ({IFL}) is not supported\n")
    # do not clean any output files because if input and output match,
    # output can be copypasted by error and input can be accidentally deleted
    quit(ERA)
try:
    f = open(args.input_hpp, 'rb')
except:
    print(f"{ERP}cannot open {IFL}\n")
    cleanFile(args.output_bin)
    cleanFile(TFL)
    quit(ERR)
f.seek(0, 2)
s = f.tell()
print(f"parsing {IFL}, {s} bytes")
array_name = ""
is_written = False
array_data = bytearray()
token = ""
last_token = ""
is_array = False
a5 = False
p = 0
c = 0
try:
    while p < s:
        try:
            f.seek(p, 0)
            b = f.read(BUFSIZE)
        except KeyboardInterrupt:
            error_code = ERS
            break
        except:
            error_code = ERR
            break
        m = len(b)
        if m == 0:
            error_code = ERR
            break
        while c < m:
            if a5 and NXD:
                try:
                    array_data += bytes([int(last_token, 16)])
                except:
                    error_code = ERS
                    break
                last5 = (m - c) % 5
                t = b[c:(m - last5)].decode("latin-1").split(",")[:-1]
                for n in t:
                    if len(n) != 4:  # assuming strict "0x00,0x00," array format
                        break  # error, switching to byte-wise parsing
                    try:
                        array_data += bytes([int(n, 16)])
                        c = c + 5
                    except KeyboardInterrupt:
                        error_code = ERS
                        break
                    except:
                        break  # error, switching to byte-wise parsing
                a5 = False
                last_token = token = ""
                if error_code:
                    break
                if c >= m:
                    continue
            l = b[c]
            if isAl_Num(l):
                token += chr(l)
                if len(last_token):
                    if is_array:
                        try:
                            array_data += bytes([int(last_token, 16)])
                        except:
                            error_code = ERS
                            break
                        last_token = ""
            else:
                if len(token):
                    last_token = token
                    token = ""
                    if is_array:
                        a5 = True  # attempting 5-byte format after 1 successful number
                if 91 == l:  # [
                    array_name = last_token
                    last_token = ""
                elif 123 == l:  # {
                    if is_written:
                        print(f"{ERP}the header should contain exactly 1 array")
                        error_code = ERS
                        break
                    if is_array:
                        print(f"{ERP}array must be 1-dimensional")
                        error_code = ERS
                        break
                    is_array = True
                    last_token = ""
                elif 125 == l:  # }
                    if not len(array_name):
                        print(f"{ERP}array name not found")
                        error_code = ERS
                        break
                    if len(last_token):  # can be empty after 5-byte
                        try:
                            array_data += bytes([int(last_token, 16)])
                        except:
                            error_code = ERS
                            break
                        last_token = ""
                    e = p + c + 2
                    print("\r%0.2f%%,\t%s\u001b[K" % (e / s * 100, array_name))
                    need_tail = abs(e - s) / s >= 0.00005
                    try:
                        with open(TFL, "wb") as o:
                            o.write(array_data)
                            is_written = True
                    except KeyboardInterrupt:
                        error_code = ERS
                        break
                    except:
                        print(f"{ERP}error writing \"{TFL}\"")
                        error_code = ERW
                        break
                    array_data = bytearray()
                    array_name = ""
                    is_array = False
                    a5 = False
                elif 32 == l and is_array and NXD:
                    print(f"{ERP}array should not contain spaces")
                    error_code = ERS
                    break
            c += 1
        if error_code:
            break
        p += m
        c = 0
        if need_tail:
            print("\r%0.2f%%" % (p / s * 100), end="\u001b[K")
except KeyboardInterrupt:
    error_code = ERS
try:
    f.close()
except:
    f.close()

if error_code == 0 and (is_array or s == 0 or not is_written):
    error_code = ERS
if error_code == ERS:
    print(f"{ERP}interrupted or is unsupported syntax in {IFL}.\nNote that syntax should be \"a[]=\u007b0x00,0x01\u007d;\" and comments and digraphs aren't supported.")
elif error_code == ERR:
    print(f"{ERP}cannot read {IFL}")

cleanFile(args.output_bin)
if error_code:
    print(f"{ERP}\"{args.output_bin}\" decoding incomplete, stopped at position {p + c}, last token was: \"{last_token}\"")
    need_tail = True
else:
    try:
        os.rename(TFL, args.output_bin)
    except:
        print(f"{ERP}error renaming to \"{args.output_bin}\"")
        error_code = ERW  # treat as write error
        need_tail = True
cleanFile(TFL)
if need_tail:
    print()
quit(error_code)
