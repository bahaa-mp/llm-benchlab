"""Synthesize a self-contained CDK stack. CloudFormation deploys it without CDK bootstrap."""

import datetime as dt
import os
import tempfile
import time
from pathlib import Path


def synth(c, rid, location, expires):
    os.environ.setdefault(
        "JSII_RUNTIME_PACKAGE_CACHE_ROOT", str(Path(".cache/jsii").resolve())
    )
    from aws_cdk import App, CfnOutput, CfnResource, Fn, RemovalPolicy, Stack

    h = c["hardware"]
    with tempfile.TemporaryDirectory() as temp:
        app = App(outdir=temp, analytics_reporting=False)
        stack = Stack(app, "Bench", env={"region": h["region"]})

        def add(name, kind, **props):
            obj = CfnResource(stack, name, type="AWS::" + kind, properties=props)
            obj.override_logical_id(name)
            return obj

        bucket = add(
            "Artifacts",
            "S3::Bucket",
            BucketEncryption={
                "ServerSideEncryptionConfiguration": [
                    {"ServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}
                ]
            },
            PublicAccessBlockConfiguration={
                k: True
                for k in (
                    "BlockPublicAcls",
                    "BlockPublicPolicy",
                    "IgnorePublicAcls",
                    "RestrictPublicBuckets",
                )
            },
            LifecycleConfiguration={
                "Rules": [
                    {
                        "Status": "Enabled",
                        "ExpirationInDays": h["retention_days"],
                        "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 1},
                    }
                ]
            },
        )
        bucket.apply_removal_policy(RemovalPolicy.RETAIN)

        def role(name, service, statements, managed=None):
            return add(
                name,
                "IAM::Role",
                AssumeRolePolicyDocument={
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Principal": {"Service": service},
                            "Action": "sts:AssumeRole",
                        }
                    ],
                },
                Policies=[
                    {
                        "PolicyName": "RunScope",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": statements,
                        },
                    }
                ],
                ManagedPolicyArns=managed or [],
            )

        def allow(actions, res):
            return {"Effect": "Allow", "Action": actions, "Resource": res}

        vpc = add(
            "Vpc",
            "EC2::VPC",
            CidrBlock="10.71.0.0/24",
            EnableDnsSupport=True,
            EnableDnsHostnames=True,
        )
        sub = add(
            "Subnet",
            "EC2::Subnet",
            VpcId=vpc.ref,
            CidrBlock="10.71.0.0/25",
            AvailabilityZone=location["az"],
            MapPublicIpOnLaunch=True,
        )
        igw = add("Internet", "EC2::InternetGateway")
        attach = add(
            "Attach",
            "EC2::VPCGatewayAttachment",
            VpcId=vpc.ref,
            InternetGatewayId=igw.ref,
        )
        rt = add("Routes", "EC2::RouteTable", VpcId=vpc.ref)
        route = add(
            "Egress",
            "EC2::Route",
            RouteTableId=rt.ref,
            DestinationCidrBlock="0.0.0.0/0",
            GatewayId=igw.ref,
        )
        route.add_resource_dependency(attach)
        assoc = add(
            "Association",
            "EC2::SubnetRouteTableAssociation",
            SubnetId=sub.ref,
            RouteTableId=rt.ref,
        )
        add(
            "S3Endpoint",
            "EC2::VPCEndpoint",
            VpcId=vpc.ref,
            ServiceName="com.amazonaws." + h["region"] + ".s3",
            RouteTableIds=[rt.ref],
        )
        client = add(
            "ClientSG",
            "EC2::SecurityGroup",
            VpcId=vpc.ref,
            GroupDescription="No inbound connections",
        )
        server = add(
            "ServerSG",
            "EC2::SecurityGroup",
            VpcId=vpc.ref,
            GroupDescription="Benchmark private HTTP only",
            SecurityGroupIngress=[
                {
                    "IpProtocol": "tcp",
                    "FromPort": 8000,
                    "ToPort": 8000,
                    "SourceSecurityGroupId": client.ref,
                }
            ],
        )
        group = (
            add("Cluster", "EC2::PlacementGroup", Strategy="cluster")
            if h["placement_group"]
            else None
        )
        machines = []
        for k, sg in [("server", server), ("client", client)]:
            name = k.title()

            def arn(key):
                return Fn.join(
                    "", [bucket.get_att("Arn").to_string(), "/", rid, "/", key]
                )

            r = role(
                name + "Role",
                "ec2.amazonaws.com",
                [
                    allow(["s3:GetObject"], arn("bundle.zip")),
                    allow(["s3:PutObject"], arn(k + "/*")),
                ],
                ["arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"],
            )
            profile = add(name + "Profile", "IAM::InstanceProfile", Roles=[r.ref])
            # A second shutdown mechanism even if CloudFormation fails before scheduling.
            script = f"""#!/bin/bash
set -eu
left=$(({int(expires) - 90} - $(date +%s)))
if [ "$left" -le 0 ]; then poweroff; exit; fi
systemd-run --unit=bench-off --on-active="$left"s /usr/sbin/poweroff || poweroff
"""
            machine = add(
                name,
                "EC2::Instance",
                InstanceType=h[k],
                ImageId=location[k],
                SubnetId=sub.ref,
                SecurityGroupIds=[sg.ref],
                IamInstanceProfile=profile.ref,
                InstanceInitiatedShutdownBehavior="terminate",
                MetadataOptions={
                    "HttpTokens": "required",
                    "HttpPutResponseHopLimit": 1,
                },
                UserData=Fn.base64(script),
                Tags=[
                    {"Key": "BenchmarkRun", "Value": rid},
                    {"Key": "Name", "Value": rid + "-" + k},
                ],
                BlockDeviceMappings=[
                    {
                        "DeviceName": location.get(k + "_root", "/dev/sda1"),
                        "Ebs": {
                            "VolumeSize": max(
                                location.get(k + "_size", 0),
                                100 if k == "server" else 60,
                            ),
                            "VolumeType": "gp3",
                            "Encrypted": True,
                            "DeleteOnTermination": True,
                        },
                    }
                ],
                **({"PlacementGroupName": group.ref} if group else {}),
            )
            machine.add_resource_dependency(route)
            machine.add_resource_dependency(assoc)
            # A GPU capacity rejection should not start a billable load generator.
            if k == "client":
                machine.add_resource_dependency(machines[0])
            machines.append(machine)
            CfnOutput(stack, name + "Id", value=machine.ref)
        shutdown = role(
            "WatchdogRole",
            "scheduler.amazonaws.com",
            [
                dict(
                    allow(
                        ["ec2:TerminateInstances"],
                        "arn:aws:ec2:" + h["region"] + ":*:instance/*",
                    ),
                    Condition={"StringEquals": {"ec2:ResourceTag/BenchmarkRun": rid}},
                )
            ],
        )
        at = dt.datetime.fromtimestamp(expires - 75, dt.UTC).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        add(
            "Watchdog",
            "Scheduler::Schedule",
            FlexibleTimeWindow={"Mode": "OFF"},
            ScheduleExpression=f"at({at})",
            ScheduleExpressionTimezone="UTC",
            Target={
                "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": shutdown.get_att("Arn").to_string(),
                "Input": Fn.join(
                    "",
                    [
                        '{"InstanceIds":["',
                        machines[0].ref,
                        '","',
                        machines[1].ref,
                        '"]}',
                    ],
                ),
                "RetryPolicy": {
                    "MaximumRetryAttempts": 3,
                    "MaximumEventAgeInSeconds": 300,
                },
            },
        )
        CfnOutput(stack, "Address", value=machines[0].get_att("PrivateIp").to_string())
        CfnOutput(stack, "Bucket", value=bucket.ref)
        return app.synth().get_stack_by_name(stack.stack_name).template


def offline(c):
    return synth(
        c,
        "offline-test",
        {
            "az": "us-east-1a",
            "server": "ami-0123456789abcdef0",
            "client": "ami-0123456789abcdef1",
        },
        time.time() + 7200,
    )
